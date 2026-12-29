#pragma once

#include <draft_tree/tree.hpp>

namespace draft_tree::presets {

inline constexpr std::array<Token, 5> chain5_tokens{0, 1, 2, 3, 4};

[[nodiscard]] Error chain(Tree& tree, std::span<const Token> tokens = chain5_tokens,
                          Position base_pos = 0) noexcept;

// Fill levels from left to right, with a possibly incomplete last level.
[[nodiscard]] Error binary(Tree& tree, std::span<const Token> tokens,
                           Position base_pos = 0) noexcept;

using Head = std::span<const Token>;

// Each head supplies its top-k tokens for every parent at the previous level.
[[nodiscard]] Error medusa(Tree& tree, Token root, std::span<const Head> heads,
                           Position base_pos = 0) noexcept;

struct Proposal {
    Parent parent;
    Token token;
    double probability; // Conditional on the parent, 1 for the root.
};

// Retain top_n nodes (including the root) by cumulative path probability.
// Output IDs follow the original proposal order with gaps removed.
[[nodiscard]] Error eagle(Tree& tree, std::span<const Proposal> proposals,
                          std::size_t top_n, Position base_pos = 0) noexcept;

} // namespace draft_tree::presets
