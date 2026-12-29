#pragma once

#include "wddm/tuner.hpp"

#include <span>

namespace wddm {

struct GpuTimes {
    Nanoseconds busy_ns = 0;
    Nanoseconds idle_ns = 0;              // Sum of gaps between consecutive kernels.
    Nanoseconds max_gap_ns = 0;
    constexpr bool operator==(const GpuTimes&) const = default;
};

struct Measurement {
    Nanoseconds submit_ns = 0;            // Through the final query or graph launch.
    Nanoseconds wall_ns = 0;              // Through successful completion poll.
    Nanoseconds polling_ns = 0;           // After recording the completion event.
    std::uint64_t polls = 0;
    GpuTimes gpu{};
    constexpr bool operator==(const Measurement&) const = default;
};

struct BlockTimes {
    Nanoseconds begin;
    Nanoseconds end;
};

// One row of block timestamps per kernel in stream order. Blocks within a
// kernel may overlap. Reject malformed rows and overlapping kernel envelopes.
[[nodiscard]] GpuTimes summarize_blocks(std::span<const BlockTimes> stamps,
                                        std::size_t blocks_per_kernel);

} // namespace wddm
