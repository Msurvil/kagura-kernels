#pragma once

#include "wave_split/planner.hpp"

#include <cstdint>
#include <optional>
#include <span>

namespace wave_split {

// Decimal GB/s equals bytes/ns. These defaults are illustrative.
struct Costs {
    std::uint64_t bytes_per_expert = 1'048'576;
    double bandwidth_gb_s = 32.0;
    double launch_ns = 3'000.0;
    double compute_ns_per_pair = 5'000.0;
    double overlap = 1.0;  // Fraction of the ideal streaming overlap achieved.
};

struct Latency {
    std::uint64_t fetch_bytes = 0;
    double launch_ns = 0;
    double transfer_ns = 0;
    double compute_ns = 0;
    double hidden_ns = 0;
    double total_ns = 0;
};

// Layers and waves have barriers. Each wave can stream experts into compute.
// Invalid plans, invalid costs and unrepresentable totals return nullopt.
[[nodiscard]] std::optional<Latency> estimate_round(std::span<const Plan> layers,
                                                     Costs costs = {}) noexcept;

[[nodiscard]] inline std::optional<Latency> estimate_layer(const Plan& layer,
                                                          Costs costs = {}) noexcept {
    return estimate_round({&layer, 1}, costs);
}

}  // namespace wave_split
