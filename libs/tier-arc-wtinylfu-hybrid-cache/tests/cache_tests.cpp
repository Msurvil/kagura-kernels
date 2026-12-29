// SPDX-License-Identifier: MIT
#include <tier_cache/cache.hpp>

#include "directory.hpp"
#include "sketch.hpp"
#include "../workloads/trace.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>

void zero_allocations();

namespace {

using namespace tier_cache;
using workload::high;
using workload::low;
using Id = std::uint32_t;
using Bytes = std::uint64_t;

[[noreturn]] void failure(const char* expression, int line) {
    std::fprintf(stderr, "cache_tests.cpp line %d: %s\n", line, expression);
    std::abort();
}

#define CHECK(...) do { if (!(__VA_ARGS__)) failure(#__VA_ARGS__, __LINE__); } while (false)

constexpr Key key(Id i) { return {0, i}; }

template<class Cache>
void admission(Cache& cache, Key k, Bytes bytes) {
    const auto result = cache.access(k, bytes);
    CHECK(result.status == Status::admitted);
    CHECK(result.resident());
    CHECK(cache.lookup(k)->slot == result.slot);
}

template<class Cache>
void size_case(unsigned expected) {
    const Bytes budget = low + (expected == 1 ? low + high : low * 2);
    Cache cache(budget, 8);
    const auto core = cache.pin(key(1), low);
    CHECK(core.resident());
    admission(cache, key(2), low);
    admission(cache, key(3), low);
    auto result = cache.access(key(4), high);
    if (result.status == Status::filtered) {
        CHECK(cache.evictions().empty());
        CHECK(cache.resident_bytes() == low * 3);
        result = cache.access(key(4), high);
    }
    CHECK(result.status == Status::admitted);
    CHECK(cache.evictions().size() == expected);
    for (const auto& victim : cache.evictions()) {
        CHECK(victim.key == key(2) || victim.key == key(3));
        CHECK(victim.bytes == low && !cache.lookup(victim.key));
        CHECK(victim.slot != core.slot);
    }
    CHECK(cache.lookup(key(1))->slot == core.slot);
    CHECK(cache.resident_bytes() == low * (3 - expected) + high);
    CHECK(cache.resident_bytes() <= budget && cache.check_invariants());
}

void byte_budget() {
    for (unsigned n : {1u, 2u}) {
        size_case<HybridCache>(n);
        size_case<LruCache>(n);
    }
    // A low-frequency window eviction alone is insufficient. Losing the
    // second comparison must leave even the first proposed victim intact.
    HybridCache cache(2 * low, 2);
    admission(cache, key(1), low);
    for (int i = 0; i < 20; ++i) CHECK(cache.access(key(1), low).status == Status::hit);
    admission(cache, key(2), low);
    for (int i = 0; i < 3; ++i) {
        CHECK(cache.access(key(3), high).status == Status::filtered);
        CHECK(cache.lookup(key(1)) && cache.lookup(key(2)));
        CHECK(cache.evictions().empty() && cache.resident_bytes() == 2 * low);
        CHECK(cache.check_invariants());
    }
}

template<class Cache>
void pins() {
    Cache cache(2 * high + 2 * low, 5);
    const auto core = cache.pin({1, 7}, high);
    const auto other = cache.access({2, 7}, low);
    CHECK(core.status == Status::admitted && other.status == Status::admitted);
    CHECK(cache.pin({2, 7}, low).slot == other.slot);
    CHECK(cache.pin({1, 7}, high).status == Status::hit);
    CHECK(cache.pinned_bytes() == high + low);
    for (Id i = 0; i < 30000; ++i) {
        const Bytes size = (i & 1) ? high : low;
        const Key candidate{3, i % 130};
        for (int j = 0; j < 2; ++j) {
            const auto result = cache.access(candidate, size);
            CHECK(result.resident() || result.status == Status::filtered);
            for (const auto& victim : cache.evictions()) {
                CHECK(victim.slot != core.slot && victim.slot != other.slot);
            }
        }
        CHECK(cache.lookup({1, 7})->slot == core.slot && cache.lookup({1, 7})->pinned);
        CHECK(cache.lookup({2, 7})->slot == other.slot && cache.lookup({2, 7})->pinned);
    }
    CHECK(cache.pin(key(99), high + low).resident());
    CHECK(cache.pinned_bytes() == cache.capacity_bytes());
    CHECK(cache.access(key(0), 1).status == Status::no_space);
    CHECK(cache.pin(key(1), 1).status == Status::no_space);
    CHECK(cache.pin({1, 7}, low).status == Status::size_mismatch);
    CHECK(cache.lookup({1, 7})->bytes == high && cache.check_invariants());

    Cache slot_bound(1000, 1);
    CHECK(slot_bound.pin(key(1), 1).resident());
    CHECK(slot_bound.pin(key(2), 1).status == Status::no_space);
    CHECK(slot_bound.access(key(2), 1).status == Status::no_space);
    CHECK(slot_bound.check_invariants());
}

void pinned() {
    pins<LruCache>();
    pins<HybridCache>();
}

struct Shadow {
    Key key{};
    Bytes bytes = 0;
    bool pinned = false;
};

template<class Cache>
void stress() {
    constexpr Id slots = 48;
    constexpr Bytes budget = 29 * high + low / 3;
    Cache cache(budget, slots);
    std::array<Shadow, slots> mirror{};
    std::mt19937 random(73913);
    Bytes total = 0;
    Id count = 0;
    for (Id i = 0; i < 100000; ++i) {
        const bool pin = i % 20000 == 0;
        const auto range = i % 5 ? 40u : 512u;
        const Id rank = static_cast<Id>(random() % range);
        const Key k = pin ? Key{1000, i} : Key{rank / 16, rank % 16};
        const Bytes bytes = rank % 7 == 0 ? low / 3 : (rank % 2 ? low : high);
        const auto previous = cache.lookup(k);
        const auto result = pin ? cache.pin(k, bytes) : cache.access(k, bytes);
        CHECK((result.status == Status::hit) == previous.has_value());
        CHECK(result.status == Status::admitted || cache.evictions().empty());
        for (const auto& victim : cache.evictions()) {
            CHECK(victim.slot < slots);
            auto& old = mirror[victim.slot];
            CHECK(old.key == victim.key && old.bytes == victim.bytes && !old.pinned);
            CHECK(!cache.lookup(old.key));
            total -= old.bytes;
            --count;
            old = {};
        }
        if (result.status == Status::admitted) {
            CHECK(result.slot < slots && mirror[result.slot].bytes == 0);
            mirror[result.slot] = {k, bytes, pin};
            total += bytes;
            ++count;
        } else if (previous) {
            CHECK(result.slot == previous->slot && mirror[result.slot].key == k);
        } else {
            CHECK(!pin && result.status == Status::filtered && !cache.lookup(k));
        }
        CHECK(cache.resident_count() == count && cache.resident_bytes() == total);
        CHECK(total <= budget);
        CHECK(cache.check_invariants());
    }
}

void mixed_invariants() {
    stress<HybridCache>();
    stress<LruCache>();
}

template<class Cache>
workload::Metrics alternating(const std::vector<workload::Request>& trace) {
    Cache cache(workload::capacity, workload::slots);
    workload::warm(cache);
    const auto metrics = workload::replay(cache, trace);
    CHECK(cache.check_invariants());
    return metrics;
}

void scan_resistance() {
    const auto trace = workload::trace(128, true);
    const auto hybrid = alternating<HybridCache>(trace);
    const auto lru = alternating<LruCache>(trace);
    const auto n = hybrid.decode_requests;
    CHECK(n == lru.decode_requests && n == 128 * workload::decode_length);
    CHECK(hybrid.decode_hits * 100 > 95 * n);
    CHECK(hybrid.decode_hits * 100 > lru.decode_hits * 100 + 20 * n);
    CHECK(hybrid.missed_bytes < lru.missed_bytes);
    std::printf("Decode hits over %llu requests: hybrid %llu, LRU %llu\n",
                static_cast<unsigned long long>(n),
                static_cast<unsigned long long>(hybrid.decode_hits),
                static_cast<unsigned long long>(lru.decode_hits));
}

// Set up two T1 entries, then touch the window to move it to T2.
void promote(HybridCache& cache) {
    for (Id i = 1; i <= 3; ++i) admission(cache, key(i), 10);
    CHECK(cache.access(key(3), 10).status == Status::hit);
    CHECK(cache.access(key(4), 10).status == Status::filtered);
    admission(cache, key(4), 10);
    CHECK(cache.evictions().size() == 1 && cache.evictions()[0].key == key(1));
}

void arc_feedback() {
    HybridCache cache(30, 3);
    promote(cache);
    CHECK(cache.recency_target_bytes() == 0);
    admission(cache, key(1), 10); // B1 return
    CHECK(cache.recency_target_bytes() == 10);
    CHECK(cache.access(key(5), 10).status == Status::filtered);
    admission(cache, key(5), 10);
    CHECK(cache.evictions().size() == 1 && cache.evictions()[0].key == key(3));
    admission(cache, key(3), 10); // B2 return
    CHECK(cache.recency_target_bytes() == 0 && cache.check_invariants());

    HybridCache shrinking(30, 3);
    promote(shrinking);
    admission(shrinking, key(1), 10);
    CHECK(shrinking.recency_target_bytes() == 10);
    CHECK(shrinking.pin(key(9), 25).resident());
    CHECK(shrinking.recency_target_bytes() == 5 && shrinking.check_invariants());
}

void window() {
    HybridCache cache(30, 3);
    promote(cache);
    admission(cache, key(5), 10); // outgoing repeated 4 beats single-touch 2
    CHECK(!cache.lookup(key(2)) && cache.lookup(key(4)));
    for (Id i = 6; i <= 200; ++i) {
        admission(cache, key(i), 10);
        CHECK(cache.lookup(key(3)) && cache.lookup(key(4)));
        CHECK(!cache.lookup(key(i - 1)) && cache.check_invariants());
    }
}

void sketch() {
    detail::Sketch sketch(64);
    constexpr auto adjacent = 0x1111000040000000ULL;
    constexpr auto filler = 0xffffffffffffffffULL;
    CHECK(sketch.estimate(0) == 0);
    CHECK(sketch.record(0) == 1);
    CHECK(sketch.record(0) == 2);
    for (int i = 2; i < 32; ++i) (void)sketch.record(0);
    CHECK(sketch.estimate(0) == 16 && sketch.estimate(adjacent) == 0);
    for (int i = 0; i < 10; ++i) (void)sketch.record(adjacent);
    CHECK(sketch.estimate(adjacent) == 10 && sketch.estimate(0) == 16);
    for (int i = 42; i < 640; ++i) (void)sketch.record(filler);
    CHECK(sketch.estimate(0) == 16);
    (void)sketch.record(filler);
    CHECK(sketch.estimate(0) == 7 && sketch.estimate(adjacent) == 4);
    CHECK(sketch.record(0) == 1); // doorkeeper was cleared
    CHECK(sketch.estimate(0) == 8);
    for (int i = 0; i < 4 * 640; ++i) (void)sketch.record(filler);
    CHECK(sketch.estimate(0) == 0 && sketch.estimate(adjacent) == 0);
}

void collisions() {
    // Force wraparound, identical homes, interior holes, and 96 radix leaves.
    constexpr Id n = 128;
    detail::Directory table(n);
    std::array<Bytes, n + 1> keys{};
    Id found = 0;
    for (Bytes x = 0; found < keys.size(); ++x) {
        if ((detail::mix(x) & 255) == 253) keys[found++] = x;
    }
    for (Id cycle = 0; cycle < 20; ++cycle) {
        for (Id i = 0; i < n; ++i) {
            const Id k = (i * 57 + cycle) % n;
            table.insert(keys[k], detail::mix(keys[k]), k);
        }
        CHECK(table.size() == n && table.valid());
        CHECK(table.find(keys[n], detail::mix(keys[n])) == detail::nil);
        for (Id i = 0; i < n; ++i) {
            const Id k = (i * 21 + cycle) % n;
            const auto hash = detail::mix(keys[k]);
            CHECK(table.find(keys[k], hash) == k);
            table.erase(keys[k], hash);
            CHECK(table.find(keys[k], hash) == detail::nil && table.valid());
        }
        CHECK(table.size() == 0);
    }

    LruCache cache(64, 64);
    Id inserted = 0;
    for (Id i = 0; inserted < 256; ++i) {
        if ((detail::mix(i) & 127) != 127) continue;
        admission(cache, key(i), 1);
        CHECK(cache.check_invariants());
        ++inserted;
    }
}

void lru_reference() {
    constexpr Id limit = 17;
    constexpr Bytes budget = 140;
    LruCache cache(budget, limit);
    struct Reference {
        Id time = 0;
        Id slot = no_slot;
        Bytes bytes = 0;
    };
    std::array<Reference, 64> reference{};
    Bytes total = 0;
    Id count = 0;
    std::mt19937 random(337);
    for (Id tick = 1; tick <= 30000; ++tick) {
        const Id k = random() % 64;
        const Bytes bytes = k % 19 + 1;
        auto& ref = reference[k];
        const auto result = cache.access(key(k), bytes);
        const auto victims = cache.evictions();
        Id v = 0;
        if (ref.time) {
            CHECK(result.status == Status::hit && ref.slot == result.slot);
        } else {
            CHECK(result.status == Status::admitted);
            while (total + bytes > budget || count == limit) {
                Id oldest = 0;
                for (Id i = 0; i < reference.size(); ++i) {
                    if (reference[i].time &&
                        (!reference[oldest].time || reference[i].time < reference[oldest].time)) {
                        oldest = i;
                    }
                }
                auto& removed = reference[oldest];
                CHECK(v < victims.size() && victims[v].key == key(oldest));
                CHECK(victims[v].bytes == removed.bytes && victims[v].slot == removed.slot);
                ++v;
                total -= removed.bytes;
                removed = {};
                --count;
            }
            total += bytes;
            ++count;
        }
        ref = {tick, result.slot, bytes};
        CHECK(v == victims.size() && cache.resident_count() == count);
        CHECK(cache.resident_bytes() == total && cache.check_invariants());
    }
}

template<class Cache>
void limits() {
    constexpr Bytes max = std::numeric_limits<Bytes>::max();
    Cache empty(0, 2);
    CHECK(empty.access({}, 0).status == Status::invalid_size);
    CHECK(empty.pin({}, 1).status == Status::no_space);
    CHECK(empty.check_invariants());

    Cache cache(max, 4);
    constexpr Key a{0, 0};
    constexpr Key b{no_slot, no_slot};
    admission(cache, a, max - 1);
    admission(cache, b, 1);
    CHECK(cache.resident_bytes() == max);
    CHECK(cache.access(a, 4).status == Status::size_mismatch);
    CHECK(cache.pin(a, 0).status == Status::invalid_size);
    CHECK(cache.lookup(a)->bytes == max - 1);
    CHECK(cache.pin(key(3), max).status == Status::admitted);
    CHECK(cache.resident_bytes() == max && cache.evictions().size() == 2);
    CHECK(cache.access(key(3), max).status == Status::hit);
    CHECK(cache.evictions().empty() && cache.check_invariants());

    Cache small(10, 2);
    CHECK(small.access(a, 11).status == Status::no_space);
    admission(small, {1, 17}, 1);
    admission(small, {2, 17}, 1);
    CHECK(small.lookup({1, 17})->slot != small.lookup({2, 17})->slot);
    CHECK(small.check_invariants());
    for (Id bad : {0u, no_slot}) {
        bool threw = false;
        try {
            Cache invalid(10, bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void boundaries() {
    limits<HybridCache>();
    limits<LruCache>();
}

template<class Cache>
void bounded_plan() {
    constexpr Id n = max_victims + 1;
    Cache cache(n, n);
    for (Id i = 0; i < n; ++i) admission(cache, key(i), 1);
    CHECK(cache.pin(key(n), n).status == Status::victim_limit);
    CHECK(cache.evictions().empty() && cache.resident_bytes() == n);
    for (Id i = 0; i < n; ++i) CHECK(cache.lookup(key(i))->slot == i);
    CHECK(cache.check_invariants());
    CHECK(cache.pin(key(n), max_victims).status == Status::admitted);
    CHECK(cache.evictions().size() == max_victims && cache.resident_count() == 2);
    CHECK(cache.resident_bytes() == n && cache.check_invariants());
}

void victim_limit() {
    bounded_plan<HybridCache>();
    bounded_plan<LruCache>();
}

} // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    constexpr Test tests[] = {
        {"byte_budget", byte_budget}, {"pinned", pinned}, {"mixed_invariants", mixed_invariants},
        {"scan_resistance", scan_resistance}, {"arc_feedback", arc_feedback}, {"window", window},
        {"sketch", sketch}, {"collisions", collisions}, {"lru_reference", lru_reference},
        {"boundaries", boundaries}, {"victim_limit", victim_limit},
        {"zero_allocations", zero_allocations},
    };
    for (const auto& test : tests) {
        if (argc == 2 && test.name == argv[1]) {
            test.run();
            return 0;
        }
    }
    std::fputs("Expected a registered CTest case name\n", stderr);
    return 2;
}
