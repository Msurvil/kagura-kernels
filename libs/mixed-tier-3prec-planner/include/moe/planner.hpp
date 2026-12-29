#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace moe {

using Bytes = std::uint64_t;
enum class Precision : std::uint8_t { P_high, P_mid, P_low };
enum class Tier : std::uint8_t { FastTier, HostTier };

struct PrecisionSpec {
    Bytes bytes{};
    double distortion{};
};

struct Layer {
    double sensitivity{1};
    std::vector<double> frequencies;
};

struct Problem {
    // Indexed by Precision, from high to low.
    std::array<PrecisionSpec, 3> precisions{};
    std::vector<Layer> layers;
    Bytes fast_budget{};
    Bytes host_budget{};
    Bytes min_dyn_slots{}; // Per layer, each slot holds one P_high expert.
};

struct Assignment {
    Precision precision{};
    Tier tier{};
    bool operator==(const Assignment&) const = default;
};

struct Plan {
    std::vector<Assignment> assignments; // Layer-major, then expert index.
    bool operator==(const Plan&) const = default;
};

struct Metrics {
    Bytes fast_tier_bytes{}; // Includes reserve_bytes.
    Bytes host_tier_bytes{};
    Bytes reserve_bytes{};
    double distortion{};
    double fast_hit_rate{};
    double latency{}; // Expected number of host reads per activation.
    double objective(double lambda) const;
};

// Validates the entire problem, plan, and byte limits. No allocation on success.
Metrics evaluate(const Problem&, const Plan&);

Plan solve_uniform(const Problem&, double lambda = 0);
Plan solve_greedy(const Problem&, double lambda = 0);
// Rounds individual sizes up and usable budgets down to quantum_bytes.
Plan solve_exact(const Problem&, double lambda = 0, Bytes quantum_bytes = 1);

enum class Solver { Uniform, Greedy, Exact };

struct Point {
    double lambda;
    Metrics metrics;
    Plan plan;
};

// Returns distinct nondominated sampled points in increasing distortion order.
std::vector<Point> pareto_frontier(const Problem&, std::span<const double> lambdas,
                                   Solver solver = Solver::Exact, Bytes quantum_bytes = 1);

} // namespace moe
