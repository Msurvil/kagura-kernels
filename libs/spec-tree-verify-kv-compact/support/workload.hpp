#pragma once

#include "spec_tree_kv/spec_tree_kv.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace workload {

using namespace spec_tree_kv;

inline constexpr std::size_t base = 8;
inline constexpr std::size_t capacity = 24;
inline constexpr Slot slots[]{9, 8, 22, 11, 12, 19, 10, 13, 21, 23, 16, 17, 18, 14, 20, 15};
inline constexpr NodeId path[]{0, 1, 2, 7, 3, 5};
inline constexpr std::size_t widths[]{4096, 128 * 1024};
inline constexpr int batches = 9;

inline void check(Status status) {
    if (status != Status::ok) {
        std::abort();
    }
}

inline CompactionPlan make_plan() {
    std::array<std::uint8_t, capacity> occupied{};
    occupied.fill(1);
    CompactionPlan plan;
    check(plan_compaction(base, slots, path, occupied, plan));
    return plan;
}

inline double median(std::array<double, batches> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[batches / 2];
}

} // namespace workload
