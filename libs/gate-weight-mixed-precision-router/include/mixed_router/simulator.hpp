#pragma once

#include "mixed_router/trace.hpp"

#include <iosfwd>

namespace mixed_router {

struct Configuration {
    double vram_hi_budget_gib;
    double ram_hi_budget_gib;
    float tau_gate;

    bool operator==(const Configuration&) const = default;
};

// Per-expert copy sizes and sustained transfer rates. The sweep overrides
// policy.tau_gate with the gate threshold of each configuration.
struct ReplayModel {
    Policy policy{0.15f, 1, 6, 0.5f};
    std::uint64_t mxfp4_bytes = 16ULL << 20;
    std::uint64_t iq2_xxs_bytes = 8ULL << 20;
    std::uint64_t iq1_s_bytes = 4ULL << 20;
    double ram_lo_budget_gib = 6;
    double ddr5_gib_per_s = 80;
    double nvme_gib_per_s = 7;
    double fixed_ms_per_layer = 0.02;
};

struct SimulationResult {
    Configuration config;
    double hi_mass_coverage;
    double kld_reduction;
    double ddr5_bytes_per_round;
    double nvme_bytes_per_round;
    double ms_per_round;

    bool operator==(const SimulationResult&) const = default;
};

[[nodiscard]] SimulationResult replay(const Trace& trace, Configuration config,
                                      const ReplayModel& model = {});
[[nodiscard]] std::vector<SimulationResult> sweep(
    const Trace& trace, std::span<const double> vram_hi_budgets_gib,
    std::span<const double> ram_hi_budgets_gib, std::span<const float> tau_gates,
    const ReplayModel& model = {});

// Maximize both quality metrics and minimize both byte counts and latency.
// Equal metric vectors do not dominate one another. Input order is preserved.
[[nodiscard]] bool dominates(const SimulationResult& a, const SimulationResult& b) noexcept;
[[nodiscard]] std::vector<SimulationResult> pareto_frontier(
    std::span<const SimulationResult> results);
void write_csv(std::ostream& output, std::span<const SimulationResult> results);

} // namespace mixed_router
