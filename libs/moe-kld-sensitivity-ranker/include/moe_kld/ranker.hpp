// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <span>
#include <vector>

namespace moe_kld {

struct Problem {
    // One non-increasing row per layer. Counts and probabilities are normalized per row.
    std::vector<std::vector<double>> frequencies;
    std::vector<double> delta_kld;
    std::uint64_t bytes_hi = 0;
    std::uint64_t bytes_lo = 0;
    std::uint64_t vram_budget_bytes = 0;
    std::size_t min_dyn = 0;
};

struct Weights {
    double w_qual = 1;
    double w_speed = 1;
};

struct LayerAllocation {
    std::size_t k_hi;
    std::size_t k_lo;
    double expected_kld_saved;
    double vram_hit; // Fraction of the layer's routing mass in either tier.
    bool operator==(const LayerAllocation&) const = default;
};

struct Allocation {
    std::vector<LayerAllocation> layers;
    std::uint64_t bytes_used;
    double expected_kld_saved; // Sum over layers, before weighting.
    double mean_vram_hit;      // Fraction in [0, 1].
    double utility;
    bool operator==(const Allocation&) const = default;
};

// Invalid input, including an unaffordable safety floor, throws std::invalid_argument.
[[nodiscard]] Allocation solve_uniform(const Problem&, Weights = {});
// Keeps the better of the marginal-gain queue and the uniform baseline.
[[nodiscard]] Allocation solve_greedy_marginal(const Problem&, Weights = {});
[[nodiscard]] Allocation solve_exact_dp(const Problem&, Weights = {});

struct ParetoPoint {
    Weights weights;
    Allocation allocation;
};

// Distinct nondominated exact solutions at the requested weights, in increasing KLD savings.
[[nodiscard]] std::vector<ParetoPoint> sweep_pareto_frontier(
    const Problem&, std::span<const Weights>);
void write_slot_csv(std::ostream&, const Problem&, const Allocation&);

} // namespace moe_kld
