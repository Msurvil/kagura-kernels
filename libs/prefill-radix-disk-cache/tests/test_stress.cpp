#include "test_common.hpp"

#include <random>
#include <set>

namespace test {

struct Request {
    Key key;
    prefill::RadixPrefixCache::Pin pin;
};

void run(std::size_t ram, std::size_t disk, unsigned seed) {
    using namespace prefill;
    test::TempSlab temp;
    RadixPrefixCache cache({ram, disk, temp.path});
    std::mt19937 random(seed);
    std::array<Request, 4> active;
    std::array<Key, 32> paths;
    for (auto& path : paths) {
        path.resize(2 + random() % 20);
        for (auto& t : path) t = random() % 3;
    }
    for (unsigned step = 0; step < 3500; ++step) {
        auto key = paths[random() % paths.size()];
        if (step % 3 == 0) key.resize(random() % (key.size() + 1));
        if (step % 7 == 0) key.push_back(random() % 13);
        auto& request = active[random() % active.size()];
        switch (random() % 10) {
        case 0:
        case 1:
            request.pin = cache.pin(key);
            request.key.assign(key.begin(), key.begin() + static_cast<std::ptrdiff_t>(request.pin.size()));
            break;
        case 2:
            request.pin.reset();
            request.key.clear();
            break;
        case 3:
        case 4: {
            auto before = cache.match(key);
            auto promoted = cache.promote(key);
            auto now = cache.match(key);
            CHECK(now.hits() == before.hits());
            CHECK(promoted == now.ram_hit_tokens && promoted >= before.ram_hit_tokens);
            break;
        }
        default: {
            auto before = cache.match(key);
            // Each distinct pinned prefix outside this request consumes one
            // page that admission cannot reclaim in either tier.
            std::set<Key> unavailable;
            for (const auto& current : active) {
                Key prefix;
                for (auto token : current.key) {
                    prefix.push_back(token);
                    if (prefix.size() > key.size() ||
                        !std::equal(prefix.begin(), prefix.end(), key.begin()))
                        unavailable.insert(prefix);
                }
            }
            auto kept = cache.insert(key);
            CHECK(kept == std::min(key.size(), ram + disk - unavailable.size()));
            CHECK(kept >= before.hits());
            CHECK(cache.match(key).hits() == kept);
        }
        }
        const auto stats = cache.stats();
        CHECK(stats.ram_pages <= ram && stats.disk_pages <= disk);
        CHECK(stats.nodes <= stats.ram_pages + stats.disk_pages);
        CHECK(cache.check_invariants());
        if (disk) CHECK(std::filesystem::file_size(temp.path) <= disk * sizeof(Token));
        std::set<Key> pinned_ram, pinned_disk;
        for (const auto& current : active) {
            Key prefix;
            for (auto token : current.key) {
                prefix.push_back(token);
                const auto state = cache.residency(prefix);
                CHECK(state != Residency::Evicted);
                (state == Residency::InRam ? pinned_ram : pinned_disk).insert(prefix);
            }
        }
        CHECK(stats.pinned_ram_pages == pinned_ram.size());
        CHECK(stats.pinned_disk_pages == pinned_disk.size());
        const auto plan = cache.match_and_plan_restore(key);
        std::uint64_t total = 0, end = 0;
        for (const auto& extent : plan.disk_read_extents) {
            CHECK(extent.byte_len && extent.byte_len % sizeof(Token) == 0);
            CHECK(extent.file_offset % sizeof(Token) == 0);
            CHECK(!total || end != extent.file_offset);
            total += extent.byte_len;
            end = extent.file_offset + extent.byte_len;
            CHECK(end <= disk * sizeof(Token));
        }
        CHECK(total == plan.disk_hit_tokens * sizeof(Token));
        test::check_restore(cache, key);
        if (step % 101 == 0) {
            for (const auto& path : paths) test::check_restore(cache, path);
        }
    }
    CHECK(cache.stats().evicted_pages > 0);
    if (ram && disk) {
        CHECK(cache.stats().demoted_pages > 0);
        CHECK(cache.stats().promoted_pages > 0);
    }
}

void deep_splits() {
    using namespace prefill;
    constexpr std::size_t depth = 2048;
    test::TempSlab temp;
    RadixPrefixCache cache({depth, depth, temp.path});
    const Key path(depth, 0);
    cache.insert(path);
    CHECK(cache.stats().nodes == 1);
    for (Token i = 1; i <= depth; ++i) cache.insert(Key{i});
    const auto plan = cache.match_and_plan_restore(path);
    CHECK(plan.disk_hit_tokens == depth);
    CHECK(plan.disk_read_extents.size() == depth);
    CHECK(plan.disk_read_extents.front().file_offset == (depth - 1) * sizeof(Token));
    CHECK(plan.disk_read_extents.back().file_offset == 0);
    test::check_restore(cache, path);
    auto pin = cache.pin(path);
    CHECK(cache.promote(path) == depth);
    CHECK(cache.stats().pinned_ram_pages == depth);
    CHECK(cache.check_invariants());
    pin.reset();
    CHECK(cache.stats().pinned_ram_pages == 0);
    test::check_restore(cache, path);
}

} // namespace test

int main() {
    test::run(13, 29, 111);
    test::run(31, 7, 222);
    test::run(4, 5, 333);
    test::run(0, 19, 444);
    test::run(22, 0, 555);
    test::deep_splits();
}
