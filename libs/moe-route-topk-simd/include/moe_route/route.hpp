// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace moe_route {

enum class Backend { Auto, Scalar, AVX2 };
enum class Status { Ok, InvalidArgument, InsufficientBuffer, UnsupportedBackend };

[[nodiscard]] bool backend_available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;

struct TopK {
    std::size_t k;
    bool renormalize = true;
    float routed_scaling_factor = 1.0f;
};

struct Grouping {
    std::size_t n_group;
    std::size_t topk_group;
    std::size_t group_score_top_m = 2;
};

struct Route {
    std::uint32_t expert_id;
    float weight;
};

struct GroupScore {
    std::uint32_t group_id;
    double score;
};

struct Workspace {
    // One row, reused across tokens. E floats, plus m extra when grouping with m > 2.
    std::span<float> scores;
    std::span<GroupScore> groups{}; // n_group entries for grouped routing
};

// Inputs and writable buffers must be disjoint. E is inferred from the input.
// Entries are ordered by descending selection score, then ascending expert ID.
[[nodiscard]] Status route_softmax_topk(
    std::span<const float> logits, TopK options, std::span<Route> output,
    Workspace workspace, Backend backend = Backend::Auto) noexcept;

// Empty bias disables correction. Bias affects both selection stages only.
[[nodiscard]] Status route_sigmoid_grouped_topk(
    std::span<const float> logits, TopK options, Grouping grouping,
    std::span<const float> correction_bias, std::span<Route> output,
    Workspace workspace, Backend backend = Backend::Auto) noexcept;

// Dense row-major input [tokens, E] and output [tokens, k], 1 <= tokens <= 32.
[[nodiscard]] Status route_softmax_topk_batch(
    std::span<const float> logits, std::size_t tokens, TopK options,
    std::span<Route> output, Workspace workspace, Backend backend = Backend::Auto) noexcept;

[[nodiscard]] Status route_sigmoid_grouped_topk_batch(
    std::span<const float> logits, std::size_t tokens, TopK options, Grouping grouping,
    std::span<const float> correction_bias, std::span<Route> output,
    Workspace workspace, Backend backend = Backend::Auto) noexcept;

// Stable expert buckets. Supply exactly tokens * k routes and space for
// experts + 1 offsets and tokens * k token indices. No scratch required.
[[nodiscard]] Status build_expert_csr(
    std::span<const Route> routes, std::size_t tokens, std::size_t k, std::size_t experts,
    std::span<std::size_t> offsets, std::span<std::uint32_t> token_indices) noexcept;

} // namespace moe_route
