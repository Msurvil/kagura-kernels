#include "check.hpp"
#include "longctx/arena.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

using namespace longctx;

int main() {
    CHECK(throws<std::invalid_argument>([] { ElasticKvArena arena(0); }));
    CHECK(throws<std::invalid_argument>([] { ElasticKvArena arena(4, 0); }));
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    CHECK(throws<std::length_error>([] { ElasticKvArena arena(limit); }));

    ElasticKvArena arena(3, 2);
    constexpr std::size_t page = 2 * 3 * 64 * sizeof(float);
    CHECK(arena.page_bytes() == page);
    CHECK(throws<std::out_of_range>([&] { arena.read(42); }));
    for (auto id : {1, 2, 3}) {
        arena.create(id);
        arena.resize(id, 67);
    }
    CHECK(throws<std::invalid_argument>([&] { arena.create(1); }));
    CHECK(throws<std::length_error>([&] { arena.resize(1, limit); }));
    CHECK(arena.stats().live_tokens == 201);

    std::vector<float> keys(67 * 3), values(keys.size());
    std::iota(keys.begin(), keys.end(), 1.f);
    std::iota(values.begin(), values.end(), -400.f);
    arena.set_idle(3);
    arena.write(3, 0, keys, values);
    const float marker[]{8, 9, 10, 11, 12, 13};
    arena.write(3, 63, marker, marker);
    std::copy_n(marker, 6, keys.begin() + 63 * 3);
    std::copy_n(marker, 6, values.begin() + 63 * 3);
    CHECK(throws<std::out_of_range>([&] { arena.write(3, 66, marker, marker); }));
    CHECK(throws<std::out_of_range>([&] { arena.write(3, limit, {}, {}); }));
    CHECK(throws<std::invalid_argument>([&] { arena.write(3, 0, marker, values); }));
    CHECK(throws<std::invalid_argument>([&] { arena.write(3, 0, {marker, 1}, {marker, 1}); }));
    arena.set_idle(1);
    arena.set_idle(2);
    arena.set_idle(2, false);
    CHECK(arena.evict_idle() == 1);
    CHECK(throws<std::out_of_range>([&] { arena.resize(1, 1); }));
    auto stats = arena.stats();
    CHECK(stats.live_pages == 4 && stats.sequences == 2 && stats.live_tokens == 134);
    CHECK(stats.reserved_bytes == 4 * page && stats.peak_bytes == 6 * page);
    CHECK(stats.reclaimed_bytes == 2 * page && stats.allocated_bytes == 6 * page);
    {
        auto view = arena.read(3);
        CHECK(view.size() == 67 && view.pages() == 2);
        for (std::size_t i = 0; i < view.pages(); ++i) {
            const auto p = view.page(i);
            CHECK(p.tokens == (i ? 3 : 64));
            CHECK(p.keys.size() == p.tokens * 3 && p.values.size() == p.tokens * 3);
            CHECK(std::equal(p.keys.begin(), p.keys.end(), keys.begin() + i * 192));
            CHECK(std::equal(p.values.begin(), p.values.end(), values.begin() + i * 192));
        }
        CHECK(throws<std::out_of_range>([&] { view.page(2); }));
    }
    arena.release(2);
    CHECK(arena.compact() == 2 * page);
    CHECK(arena.compact() == 0);
    arena.resize(3, 0);
    CHECK(arena.stats().reserved_bytes == 2 * page);
    CHECK(arena.compact() == 2 * page);
    arena.resize(3, 1);
    CHECK(arena.read(3).page(0).values[0] == 0);
    arena.release(3);
    CHECK(throws<std::out_of_range>([&] { arena.release(3); }));
    stats = arena.stats();
    CHECK(stats.sequences == 0 && stats.live_pages == 0 && stats.reserved_bytes == 0);
    CHECK(stats.allocated_bytes == 8 * page && stats.reclaimed_bytes == stats.allocated_bytes);
    CHECK(stats.peak_bytes == 6 * page);
}
