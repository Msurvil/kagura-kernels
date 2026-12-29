// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace spec_medusa {

using Probabilities = std::vector<std::vector<double>>;
inline constexpr std::size_t no_parent = std::numeric_limits<std::size_t>::max();

struct Node {
    std::size_t parent_index; // Index in the same tree, or no_parent for depth 1.
    std::size_t depth;        // First draft token is at depth 1.
    std::size_t rank_choice;  // Zero-based column in probs[depth - 1].

    bool operator==(const Node&) const = default;
};

using DraftTree = std::vector<Node>;

// The implicit root costs no budget. Uses as many nodes as fit, up to node_budget.
// Optional caps bound total nodes at each of the max_depth draft levels.
// Throws std::invalid_argument for malformed dimensions or probabilities.
[[nodiscard]] DraftTree build_optimal_draft_tree(
    const Probabilities& probs, std::size_t node_budget, std::size_t max_depth,
    std::size_t max_branching, std::span<const std::size_t> depth_caps = {});

// One guaranteed token plus the sum of all draft path probabilities.
// Throws std::invalid_argument for invalid paths, probabilities or duplicate ranks.
[[nodiscard]] double expected_accepted_tokens(std::span<const Node> tree,
                                              const Probabilities& probs);

[[nodiscard]] constexpr std::size_t mask_words_per_row(std::size_t nodes) noexcept {
    return nodes / 64 + (nodes % 64 != 0 ? 1 : 0);
}

// Row-major, low bit first. Every row includes the node itself and all ancestors.
// Parents must precede children. Returns false on invalid order or short storage.
[[nodiscard]] bool build_causal_mask(std::span<const std::size_t> parent_index,
                                     std::span<std::uint64_t> mask) noexcept;

struct FlatTreeBuffers {
    std::span<std::size_t> parent_index;
    std::span<std::size_t> depth;
    std::span<std::size_t> rank_choice;
    std::span<std::uint64_t> ancestor_mask; // n * mask_words_per_row(n) words
    std::span<std::size_t> fanout_by_depth; // [d] counts edges from d to d+1
};

// Accepts any storage order. Emits stable breadth-first order and remaps parents.
// All views must be disjoint. Neither runtime function allocates. On malformed
// topology or insufficient space, returns false without writing any outputs.
[[nodiscard]] bool flatten_draft_tree(std::span<const Node> tree,
                                      FlatTreeBuffers out) noexcept;

} // namespace spec_medusa
