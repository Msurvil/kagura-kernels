// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "wddm/graph_cache.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace {

using wddm::GraphCache;
using wddm::GraphHandle;
using wddm::GraphKey;
using wddm::InsertResult;

static_assert(!std::is_copy_constructible_v<GraphCache>);
static_assert(!std::is_move_constructible_v<GraphCache>);
constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max();

constexpr GraphKey key(std::uint32_t i) {
    return {i, 512, 0x8080, 7};
}

struct Log {
    std::array<int, 16> tokens{};
    std::array<GraphHandle, 32> released{};
    std::size_t count{};

    GraphHandle handle(std::size_t i) { return &tokens[i]; }

    static void destroy(void* context, GraphHandle handle) noexcept {
        auto& log = *static_cast<Log*>(context);
        CHECK(log.count < log.released.size());
        log.released[log.count++] = handle;
    }

    void add(GraphCache& cache, std::uint32_t i, std::uint64_t bytes, bool pinned = false) {
        CHECK(cache.insert(key(i), handle(i), bytes, pinned) == InsertResult::inserted);
    }
};

void configuration() {
    try {
        GraphCache bad(1, 10, nullptr);
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
    try {
        GraphCache bad(std::numeric_limits<std::size_t>::max(), 0, Log::destroy);
        CHECK(false);
    } catch (const std::length_error&) {
    }

    Log log;
    GraphCache disabled(0, max_bytes, Log::destroy, &log);
    CHECK(disabled.capacity() == 0);
    CHECK(disabled.insert(key(0), log.handle(0), 0) == InsertResult::insufficient_space);
    CHECK(disabled.lookup(key(0)) == nullptr);
    CHECK(!disabled.erase(key(0)));
    CHECK(!disabled.set_pinned(key(0), true));
    CHECK(disabled.set_budget(0));
    CHECK(disabled.stats().live_instantiations == 0);
    CHECK(log.count == 0);
}

void key_identity() {
    constexpr std::array keys{
        GraphKey{}, GraphKey{1, 0, 0, 0}, GraphKey{0, 1, 0, 0},
        GraphKey{0, 0, 1, 0}, GraphKey{0, 0, 0, 1},
        GraphKey{0x80000000U, 0, 0, 0}, GraphKey{0, 0x80000000U, 0, 0},
        GraphKey{0, 0, 1ULL << 63, 0}, GraphKey{0, 0, 0, 1ULL << 63},
        GraphKey{0xffffffffU, 0xffffffffU, max_bytes, max_bytes}
    };
    Log log;
    GraphCache cache(keys.size(), keys.size(), Log::destroy, &log);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        CHECK(cache.insert(keys[i], log.handle(i), 1) == InsertResult::inserted);
    }
    for (std::size_t i = 0; i < keys.size(); ++i) {
        CHECK(cache.lookup(keys[i]) == log.handle(i));
    }
    CHECK(log.count == 0);
}

void lookup_stats() {
    Log log;
    GraphCache cache(3, 75, Log::destroy, &log);
    CHECK(cache.stats().hit_rate() == 0.0);
    CHECK(cache.lookup(key(3)) == nullptr);
    log.add(cache, 3, 12);
    log.add(cache, 4, 60, true);
    CHECK(!cache.peek(key(0)));
    const auto info = cache.peek(key(4));
    CHECK(info && info->pinned && info->estimated_vram_bytes == 60);
    CHECK(cache.lookup(key(3)) == log.handle(3));
    CHECK(cache.lookup(key(4)) == log.handle(4));
    CHECK(cache.lookup(key(4)) == log.handle(4));

    const auto stats = cache.stats();
    CHECK(stats.hits == 3 && stats.misses == 1 && stats.hit_rate() == 0.75);
    CHECK(stats.live_instantiations == 2 && stats.pinned_count == 1);
    CHECK(stats.live_vram_bytes == 72 && stats.pinned_vram_bytes == 60);
    CHECK(stats.max_graph_vram_bytes == 75);
}

void lru_order() {
    Log log;
    GraphCache cache(3, 100, Log::destroy, &log);
    log.add(cache, 0, 1);
    log.add(cache, 1, 1);
    log.add(cache, 2, 1);
    CHECK(cache.lookup(key(0)) == log.handle(0));
    CHECK(cache.lookup(key(0)) == log.handle(0));
    CHECK(cache.peek(key(1)));
    log.add(cache, 3, 1);
    CHECK(log.count == 1 && log.released[0] == log.handle(1));
    CHECK(cache.lookup(key(0)) == log.handle(0));
    log.add(cache, 4, 1);
    CHECK(log.count == 2 && log.released[1] == log.handle(2));
    CHECK(!cache.peek(key(1)) && !cache.peek(key(2)));
    CHECK(cache.stats().live_instantiations == 3);
    CHECK(cache.stats().evictions == 2);
}

void multi_eviction() {
    Log log;
    GraphCache cache(6, 20, Log::destroy, &log);
    log.add(cache, 0, 3);
    log.add(cache, 1, 2, true);
    log.add(cache, 2, 5);
    log.add(cache, 3, 10);
    CHECK(cache.lookup(key(0)) == log.handle(0));
    log.add(cache, 4, 15);
    CHECK(log.count == 2);
    CHECK(log.released[0] == log.handle(2) && log.released[1] == log.handle(3));
    CHECK(cache.stats().live_vram_bytes == 20);
    CHECK(cache.stats().live_instantiations == 3);
    log.add(cache, 5, 18);
    CHECK(log.count == 4);
    CHECK(log.released[2] == log.handle(0) && log.released[3] == log.handle(4));
    CHECK(cache.stats().live_vram_bytes == 20);
    CHECK(cache.stats().evictions == 4);
}

void pinned_pressure() {
    Log log;
    GraphCache cache(3, 60, Log::destroy, &log);
    log.add(cache, 0, 20, true);
    log.add(cache, 1, 10);
    log.add(cache, 2, 10, true);
    CHECK(cache.set_pinned(key(1), true));
    CHECK(cache.set_pinned(key(1), true));
    CHECK(cache.stats().pinned_count == 3);
    CHECK(cache.insert(key(3), log.handle(3), 1) == InsertResult::insufficient_space);
    CHECK(cache.set_pinned(key(2), false));
    CHECK(cache.set_pinned(key(0), false));
    CHECK(cache.set_pinned(key(2), false));
    CHECK(log.count == 0);
    log.add(cache, 3, 1);
    CHECK(log.count == 1 && log.released[0] == log.handle(2));
    CHECK(cache.stats().pinned_vram_bytes == 10);
    CHECK(cache.erase(key(1)));
    CHECK(log.count == 2 && log.released[1] == log.handle(1));
    CHECK(cache.stats().pinned_count == 0);
}

void budget_resize() {
    Log log;
    GraphCache cache(4, 40, Log::destroy, &log);
    log.add(cache, 0, 5);
    log.add(cache, 1, 15, true);
    log.add(cache, 2, 20);
    CHECK(!cache.set_budget(14));
    CHECK(cache.stats().max_graph_vram_bytes == 40 && log.count == 0);
    CHECK(cache.set_budget(35));
    CHECK(log.count == 1 && log.released[0] == log.handle(0));
    CHECK(cache.set_budget(15));
    CHECK(log.count == 2 && log.released[1] == log.handle(2));
    CHECK(cache.stats().live_vram_bytes == 15);
    CHECK(cache.set_budget(200));
    log.add(cache, 3, 185);
    CHECK(cache.set_pinned(key(1), false));
    CHECK(cache.set_budget(0));
    CHECK(cache.stats().live_vram_bytes == 0 && cache.stats().evictions == 4);
}

void admission_failure() {
    Log log;
    {
        GraphCache cache(3, 100, Log::destroy, &log);
        log.add(cache, 0, 55);
        log.add(cache, 1, 45, true);
        CHECK(cache.insert(key(2), nullptr, 1) == InsertResult::null_handle);
        CHECK(cache.insert(key(0), log.handle(2), 30, true) == InsertResult::duplicate_key);
        CHECK(cache.insert(key(2), log.handle(2), 101) == InsertResult::insufficient_space);
        CHECK(cache.insert(key(2), log.handle(2), 56) == InsertResult::insufficient_space);
        CHECK(log.count == 0 && cache.stats().evictions == 0);
        const auto info = cache.peek(key(0));
        CHECK(info && info->handle == log.handle(0) && !info->pinned);
        CHECK(info->estimated_vram_bytes == 55 && cache.stats().live_vram_bytes == 100);
    }
    CHECK(log.count == 2 && log.released[0] != log.released[1]);
    CHECK(log.released[0] != log.handle(2) && log.released[1] != log.handle(2));
}

void factory_lifetime() {
    Log log;
    int calls = 0;
    {
        GraphCache cache(2, 32, Log::destroy, &log);
        log.add(cache, 1, 8, true);
        log.add(cache, 2, 24);
        const auto create = [&]() noexcept {
            ++calls;
            CHECK(log.count == 1 && log.released[0] == log.handle(2));
            CHECK(!cache.peek(key(2)) && cache.stats().live_vram_bytes == 8);
            return log.handle(3);
        };
        CHECK(!cache.get_or_create(key(3), 25, create));
        CHECK(calls == 0 && log.count == 0);
        CHECK(cache.get_or_create(key(3), 24, create) == log.handle(3));
        CHECK(cache.get_or_create(key(3), 64, create, true) == log.handle(3));
        CHECK(calls == 1);
        const auto info = cache.peek(key(3));
        CHECK(info && !info->pinned && info->estimated_vram_bytes == 24);
        CHECK(!cache.get_or_create(key(4), 24, [&]() noexcept -> GraphHandle {
            ++calls;
            return nullptr;
        }));
        CHECK(calls == 2 && log.count == 2 && log.released[1] == log.handle(3));
        CHECK(cache.stats().live_vram_bytes == 8 && cache.stats().live_instantiations == 1);
        CHECK(cache.stats().misses == 3 && cache.stats().hits == 1);
        CHECK(cache.get_or_create(key(4), 24, [&]() noexcept { return log.handle(4); }, true));
        CHECK(cache.stats().pinned_count == 2);
    }
    CHECK(log.count == 4);
    CHECK((log.released[2] == log.handle(1) && log.released[3] == log.handle(4)) ||
          (log.released[2] == log.handle(4) && log.released[3] == log.handle(1)));
}

void clear_reuse() {
    Log log;
    {
        GraphCache cache(2, 16, Log::destroy, &log);
        log.add(cache, 0, 2, true);
        log.add(cache, 1, 14);
        CHECK(cache.lookup(key(1)));
        cache.clear();
        cache.clear();
        CHECK(log.count == 2 && log.released[0] != log.released[1]);
        CHECK(!cache.peek(key(0)) && !cache.peek(key(1)));
        CHECK(cache.stats().live_instantiations == 0 && cache.stats().live_vram_bytes == 0);
        CHECK(cache.stats().pinned_vram_bytes == 0 && cache.stats().pinned_count == 0);
        CHECK(cache.stats().hits == 1 && cache.stats().evictions == 0);
        log.add(cache, 2, 16);
        CHECK(cache.erase(key(2)));
        CHECK(!cache.erase(key(2)));
        log.add(cache, 3, 16, true);
    }
    CHECK(log.count == 4 && log.released[2] == log.handle(2) && log.released[3] == log.handle(3));
}

void byte_limits() {
    Log log;
    GraphCache cache(3, max_bytes, Log::destroy, &log);
    log.add(cache, 0, max_bytes - 1, true);
    log.add(cache, 1, 1);
    CHECK(cache.stats().live_vram_bytes == max_bytes);
    CHECK(cache.insert(key(2), log.handle(2), 2) == InsertResult::insufficient_space);
    CHECK(log.count == 0);
    log.add(cache, 2, 1);
    CHECK(log.count == 1 && log.released[0] == log.handle(1));
    CHECK(cache.set_pinned(key(2), true));
    CHECK(cache.stats().pinned_vram_bytes == max_bytes);
    CHECK(cache.set_pinned(key(0), false));
    CHECK(cache.set_pinned(key(2), false));
    log.add(cache, 3, max_bytes);
    CHECK(cache.stats().live_vram_bytes == max_bytes && log.count == 3);
    CHECK(cache.set_budget(0));
    CHECK(cache.insert(key(4), log.handle(4), 1) == InsertResult::insufficient_space);
    log.add(cache, 4, 0, true);
    CHECK(cache.stats().live_instantiations == 1 && cache.stats().live_vram_bytes == 0);
}

void single_slot() {
    Log log;
    GraphCache cache(1, 1, Log::destroy, &log);
    log.add(cache, 0, 0, true);
    CHECK(cache.set_budget(0));
    CHECK(cache.insert(key(1), log.handle(1), 0) == InsertResult::insufficient_space);
    CHECK(cache.set_pinned(key(0), false));
    log.add(cache, 1, 0);
    CHECK(log.count == 1 && log.released[0] == log.handle(0));
    CHECK(cache.set_budget(1));
    for (std::uint32_t i = 2; i < 16; ++i) {
        log.add(cache, i, 1);
        CHECK(cache.lookup(key(i)) == log.handle(i));
        CHECK(!cache.lookup(key(i - 1)));
        CHECK(log.released[i - 1] == log.handle(i - 1));
    }
    CHECK(log.count == 15 && cache.stats().evictions == 15);
}

void callback_visibility() {
    struct Observer {
        const GraphCache* cache{};
        std::size_t remaining{};
    } observer;
    std::array keys{key(0), key(1), key(2)};
    GraphCache cache(2, 10, [](void* context, GraphHandle handle) noexcept {
        auto& state = *static_cast<Observer*>(context);
        const auto stats = state.cache->stats();
        CHECK(!state.cache->peek(*static_cast<GraphKey*>(handle)));
        CHECK(stats.live_instantiations == --state.remaining);
        CHECK(stats.live_vram_bytes <= stats.max_graph_vram_bytes);
        CHECK(stats.pinned_vram_bytes <= stats.live_vram_bytes);
    }, &observer);
    observer.cache = &cache;
    CHECK(cache.insert(keys[0], &keys[0], 5) == InsertResult::inserted);
    CHECK(cache.insert(keys[1], &keys[1], 5) == InsertResult::inserted);
    observer.remaining = 2;
    auto request = keys[2];
    CHECK(cache.get_or_create(request, 10, [&]() noexcept {
        CHECK(observer.remaining == 0 && cache.stats().live_vram_bytes == 0);
        request.adapter_epoch++;
        return &keys[2];
    }, true) == &keys[2]);
    CHECK(!cache.peek(request) && cache.lookup(keys[2]) == &keys[2]);
    observer.remaining = 1;
    cache.clear();
    CHECK(observer.remaining == 0);
}

void probe_churn() {
    constexpr std::uint32_t count = 64;
    std::array<int, count> handles{};
    std::array<GraphKey, count> keys{};
    std::size_t released = 0;
    GraphCache cache(count, count, [](void* context, GraphHandle) noexcept {
        ++*static_cast<std::size_t*>(context);
    }, &released);
    for (std::uint32_t i = 0; i < count; ++i) {
        keys[i] = key(i);
        CHECK(cache.insert(keys[i], &handles[i], 1, true) == InsertResult::inserted);
    }
    // Keep half the entries resident across repeated tombstone creation and rebuilds.
    for (std::uint32_t round = 0; round < 256; ++round) {
        for (std::uint32_t i = 0; i < count; i += 2) {
            const auto old = keys[i];
            CHECK(cache.erase(old));
            keys[i].adapter_epoch += 1;
            CHECK(cache.insert(keys[i], &handles[i], 1) == InsertResult::inserted);
            CHECK(!cache.peek(old));
        }
        for (std::uint32_t i = 0; i < count; ++i) {
            CHECK(cache.lookup(keys[i]) == &handles[i]);
        }
    }
    CHECK(released == 256 * count / 2);
    cache.clear();
    CHECK(released == 256 * count / 2 + count);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name = argv[1];
    const struct {
        std::string_view name;
        void (*run)();
    } cases[] = {
        {"configuration", configuration}, {"key_identity", key_identity},
        {"lookup_stats", lookup_stats}, {"lru_order", lru_order},
        {"multi_eviction", multi_eviction}, {"pinned_pressure", pinned_pressure},
        {"budget_resize", budget_resize}, {"admission_failure", admission_failure},
        {"factory_lifetime", factory_lifetime}, {"clear_reuse", clear_reuse},
        {"byte_limits", byte_limits}, {"probe_churn", probe_churn},
        {"single_slot", single_slot}, {"callback_visibility", callback_visibility}
    };
    for (const auto& test : cases) {
        if (test.name == name) {
            test.run();
            return 0;
        }
    }
    std::fprintf(stderr, "Unknown test '%s'\n", argv[1]);
    return 1;
}
