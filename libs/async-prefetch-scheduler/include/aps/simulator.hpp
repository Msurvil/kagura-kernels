// SPDX-License-Identifier: MIT
#pragma once

#include "aps/predictor.hpp"
#include "aps/scheduler.hpp"

namespace aps {

struct Trace {
    Shape shape;
    std::vector<Expert> routes; // contiguous [token][layer][top_k]

    std::size_t tokens() const;
    Route at(std::size_t token, Layer layer) const;
};

struct TraceConfig {
    std::uint64_t seed{42};
    double zipf_exponent{1.1};
    unsigned transition_percent{65}; // inherit the preceding layer's latent rank
    unsigned repeat_percent{15};     // inherit the previous token's rank
};

Trace make_trace(Shape shape, std::size_t tokens, TraceConfig config = {});

using Cycle = std::uint64_t;

struct SimulationConfig {
    std::size_t prefetch_budget_slots{8};
    std::uint64_t bytes_per_expert{1u << 20};
    std::uint64_t bandwidth_bytes_per_second{16'000'000'000};
    Cycle clock_hz{1'000'000'000};
    Cycle queue_latency_cycles{10'000};
    Cycle compute_cycles{300'000};
    std::vector<Cycle> layer_compute_cycles; // optional override, one per layer
};

struct SimulationResult {
    std::uint64_t resident_hits{};
    std::uint64_t nonresident_requests{};
    std::uint64_t prefetch_issued{};
    std::uint64_t prefetch_hits{}; // fully ready at the layer boundary
    std::uint64_t late_prefetches{};
    std::uint64_t cancellations{};
    std::uint64_t useful_prefetch_bytes{};
    std::uint64_t wasted_io_bytes{};
    std::uint64_t demand_bytes{};
    Cycle total_cycles{};
    Cycle stall_cycles{};
    Cycle demand_only_cycles{};
    double prefetch_hit_rate{};
    double useful_bytes_ratio{};
    double total_stall_ms{};
    double effective_tok_s{};
    double speedup{};
};

// Reset the predictor and replay a trace from a cold start. Null selects demand-only.
SimulationResult simulate(const Trace& trace, const SimulationConfig& config,
                          Predictor* predictor = nullptr, const ResidentSet* resident = nullptr);

} // namespace aps
