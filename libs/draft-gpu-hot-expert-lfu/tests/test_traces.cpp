#include "support.hpp"
#include "../bench/workload.hpp"

#include <array>
#include <cstdio>

namespace {

void exercise(bool shifting, int capacity, int pins) {
    constexpr int steps = 120'000;
    constexpr int experts = workload::experts;
    workload::Trace trace(shifting);
    hot_lfu::Cache cache({experts, capacity, 64, 2048});
    std::array<int, experts> expected{};
    expected.fill(-1);
    for (int e = 0; e < capacity; ++e) {
        CHECK(cache.seed(e, e < pins) == e);
        expected[e] = e;
    }

    std::uint64_t hits = 0;
    std::uint64_t replacements = 0;
    workload::Batch slots{};
    std::array<hot_lfu::Candidate, 4> candidates{};
    for (int step = 0; step < steps; ++step) {
        const auto ids = trace.next();
        const auto n = cache.probe_batch(ids, slots, candidates);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            CHECK(slots[i] == expected[ids[i]]);
            if (slots[i] >= 0) ++hits;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const int e = candidates[i].expert;
            CHECK(expected[e] == -1);
            const auto change = cache.promote(e);
            if (!change) continue;
            CHECK(change.slot >= pins && change.slot < capacity);
            CHECK(change.evicted >= 0 && change.evicted < experts);
            CHECK(expected[change.evicted] == change.slot);
            expected[change.evicted] = -1;
            expected[e] = change.slot;
            ++replacements;
        }
        CHECK(cache.check_invariants());
        CHECK(cache.resident_count() == capacity && cache.ghost_count() <= 64);
        int seen = 0;
        for (int e = 0; e < experts; ++e) {
            const int s = cache.slot_of(e);
            CHECK(s == expected[e]);
            if (e < pins) CHECK(s == e);
            if (s >= 0) {
                CHECK(s < capacity && cache.slot(s).expert == e);
                ++seen;
            }
        }
        CHECK(seen == capacity);
        const auto stats = cache.telemetry();
        CHECK(stats.promotions == replacements && stats.evictions == replacements);
        CHECK(stats.gpu_hits == hits && stats.cpu_misses == (step + 1) * ids.size() - hits);
    }
    CHECK(replacements > 0 && hits > 0);
    std::printf("%s  %d steps  %llu hits  %llu replacements\n", shifting ? "shifting" : "zipf",
                steps, static_cast<unsigned long long>(hits),
                static_cast<unsigned long long>(replacements));
}

}  // namespace

int main() {
    ::exercise(false, 16, 2);
    ::exercise(true, 64, 4);
}
