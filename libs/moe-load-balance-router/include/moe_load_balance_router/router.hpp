// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace moe {

using Index = std::size_t;
inline constexpr Index npos = (std::numeric_limits<Index>::max)();

enum class Policy { DROP_OVERFLOW, DROPLESS_MEGABLOCKS, REROUTE_OVERFLOW };
enum class Status { ok, invalid_argument, invalid_route, buffer_too_small, size_overflow };

struct Batch {
    Index tokens;
    Index top_k;
    Index experts;
    Index ep_ranks = 1;
    double capacity_factor = 1.0;
    Policy policy = Policy::DROP_OVERFLOW;
};

struct Routes {
    // Exactly N = tokens * top_k entries each, in token-major order.
    std::span<const Index> expert_ids;
    std::span<const float> weights;
    // One source rank per token. May be empty for a single rank.
    std::span<const Index> source_ranks = {};
};

struct Overflow {
    Index route; // token * top_k + slot
    Index requested_expert;
    Index replacement; // npos if dropped
};

// Minimum buffer lengths are listed below. All spans must be disjoint.
// Only the first result.packed entries of the packed arrays are written.
struct DispatchBuffers {
    std::span<Index> offsets;        // E + 1, CSR boundaries
    std::span<Index> offered_load;   // E, before applying capacity
    std::span<Index> packed_tokens;  // N, packed position -> input token
    std::span<Index> packed_routes;  // N, packed position -> input route
    std::span<float> packed_weights; // N, in packed order
    std::span<Index> unpermute;      // N, input route -> packed position or npos
    std::span<Overflow> overflow;    // N, may be empty for dropless
    std::span<Index> send_counts;    // EP * EP, row-major [source][destination]
    std::span<Index> scratch;        // E
};

struct Telemetry {
    double max_to_mean_ratio = 0.0;
    double cv = 0.0; // population standard deviation / mean
    double dropped_token_pct = 0.0; // tokens with no surviving routes
    double dropped_route_pct = 0.0; // individual dropped top-k assignments
};

struct DispatchResult {
    Status status = Status::ok;
    Index capacity = 0; // effective cap, at most N
    Index packed = 0;
    Index overflow_count = 0; // includes successful reroutes
    Index dropped = 0; // routes
    Index dropped_tokens = 0;
    Telemetry telemetry;
};

// Stable within each expert. Inputs must not overlap outputs. All validation
// precedes buffer writes. overflow.first(result.overflow_count) is in route order.
[[nodiscard]] DispatchResult pack_moe_dispatch(const Batch& batch, Routes routes,
                                               DispatchBuffers buffers) noexcept;

// Row-major float matrices with width columns. Input and output must not overlap.
// Pass packed_tokens.first(result.packed) to scatter.
[[nodiscard]] Status scatter_tokens(std::span<const float> tokens, Index width,
                                    std::span<const Index> packed_tokens,
                                    std::span<float> packed) noexcept;

// Sum in original top-k order. Dropped assignments contribute zero.
// Pass exactly N unpermute entries. Weights are in packed order.
[[nodiscard]] Status gather_weighted_sum(std::span<const float> expert_outputs,
                                         Index width, Index top_k,
                                         std::span<const Index> unpermute,
                                         std::span<const float> packed_weights,
                                         std::span<float> tokens) noexcept;

struct BiasState {
    std::span<float> bias;
    std::span<std::uint64_t> cumulative_load;
    std::uint64_t steps = 0;
};

// Use this step's offered_load for feedback. All three spans are disjoint with length E.
// State is unchanged on error. The caller initializes and owns the history.
[[nodiscard]] Status update_bias(BiasState& state, std::span<const Index> load,
                                 float gamma, float bound) noexcept;

} // namespace moe
