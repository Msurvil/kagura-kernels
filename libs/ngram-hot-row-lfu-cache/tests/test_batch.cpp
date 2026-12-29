#include "support.hpp"

#include <limits>
#include <utility>

using namespace ngram;

static void run(Policy policy) {
    constexpr RowId last = std::numeric_limits<RowId>::max();
    constexpr std::array<RowId, 11> ids{last, 0, 8, last, 9, 8, 0, 14, 9, 8, 14};
    constexpr std::size_t width = 2051;
    HotRowCache cache(test::exact(8, width, policy, 8));
    const auto zero = test::row<width>(0);
    auto updated = zero;
    updated[width - 1] ^= std::byte{0x5a};
    CHECK(cache.insert(0, zero) == InsertResult::inserted);
    std::array<RowView, ids.size()> views;
    std::array<std::size_t, ids.size()> misses{};
    CHECK(cache.lookup_batch({}, {}, {}) == 0);
    CHECK(cache.insert_batch({}) == 0);
    const auto count = cache.lookup_batch(ids, views, misses);
    CHECK(count == 4);
    CHECK(misses[0] == 0 && misses[1] == 2 && misses[2] == 4 && misses[3] == 7);
    CHECK(views[1].data() == views[6].data());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        CHECK(static_cast<bool>(views[i]) == (ids[i] == 0));
        if (views[i]) CHECK(test::matches(views[i], zero));
    }

    std::array<RowInput, 5> rows;
    std::array<std::array<std::byte, width>, 4> storage;
    for (std::size_t j = 0; j < count; ++j) {
        const auto id = ids[misses[j]];
        storage[j] = test::row<width>(id);
        rows[j] = {id, storage[j]};
    }
    rows.back() = {0, updated};
    std::array<InsertResult, 5> results{};
    CHECK(cache.insert_batch(rows, results) == 4);
    for (std::size_t i = 0; i < count; ++i) CHECK(results[i] == InsertResult::inserted);
    CHECK(results.back() == InsertResult::busy);
    CHECK(cache.lookup_batch(ids, views, misses) == 0);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        CHECK(test::matches(views[i], test::row<width>(ids[i])));
        CHECK(reinterpret_cast<std::uintptr_t>(views[i].data()) % HotRowCache::alignment == 0);
    }
    RowView moved(std::move(views[1]));
    CHECK(!views[1]);
    views[6].reset();
    CHECK(cache.insert(0, updated) == InsertResult::busy);
    views[2] = std::move(moved);
    CHECK(!moved && test::matches(views[2], zero));
    views[2].reset();
    CHECK(cache.insert(0, updated) == InsertResult::updated);
    CHECK(test::matches(cache.lookup(0), updated));

    test::throws<std::invalid_argument>([&] {
        (void)cache.lookup_batch(ids, std::span(views).first(10), misses);
    });
    test::throws<std::invalid_argument>([&] {
        (void)cache.lookup_batch(ids, views, std::span(misses).first(10));
    });
    test::throws<std::invalid_argument>([&] {
        (void)cache.insert_batch(rows, std::span(results).first(4));
    });
    const std::array<RowInput, 2> bad{{{77, zero}, {78, {}}}};
    test::throws<std::invalid_argument>([&] { (void)cache.insert_batch(bad); });
    CHECK(!cache.lookup(77));
    test::throws<std::invalid_argument>([&] { (void)cache.insert(0, {}); });
}

static void repeated(Policy policy) {
    HotRowCache cache(test::exact(1, 16, policy, HotRowCache::max_shards, 7));
    std::array<RowId, 1025> ids{};
    std::array<RowView, ids.size()> views;
    std::array<std::size_t, ids.size()> misses{};
    CHECK(cache.lookup_batch(ids, views, misses) == 1 && misses[0] == 0);
    test::put(cache, 0);
    CHECK(cache.lookup_batch(ids, views, misses) == 0);
    for (auto& view : views) CHECK(test::matches(view, test::row<16>(0)));
    auto held = std::move(views.back());
    for (auto& view : views) view.reset();
    CHECK(cache.insert(0, test::row<16>(77)) == InsertResult::busy);
    held.reset();
    CHECK(cache.insert(0, test::row<16>(77)) == InsertResult::updated);
}

int main() {
    run(Policy::lfu);
    run(Policy::w_tinylfu);
    repeated(Policy::lfu);
    repeated(Policy::w_tinylfu);
}
