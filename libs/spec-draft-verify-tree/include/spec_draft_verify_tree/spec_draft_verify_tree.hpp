// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace spec_verify {

using NodeId = std::int32_t;
using TokenId = std::int32_t;
inline constexpr NodeId no_node = -1;

enum class Status {
    ok,
    invalid_tree,
    invalid_position,
    invalid_token,
    buffer_too_small,
    invalid_shape,
    invalid_logits,
    invalid_distribution,
};

// Non-owning. Keep parents and workspace unchanged and alive while using the
// tree. Tokens may be refreshed between calls, e.g. for the same batch shape.
class DraftTree {
public:
    static constexpr std::size_t storage_per_node = 5;

    // Exactly one context root has parent no_node. Its token is ignored.
    // Failure leaves the tree empty. Inputs and writable spans must be disjoint.
    [[nodiscard]] Status build(std::span<const NodeId> parent_id,
                               std::span<const TokenId> token_id,
                               std::span<NodeId> workspace,
                               NodeId position_base = 0) noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return parents_.size(); }
    [[nodiscard]] NodeId root() const noexcept { return root_; }
    [[nodiscard]] auto parent_id() const noexcept { return parents_; }
    [[nodiscard]] auto token_id() const noexcept { return tokens_; }
    [[nodiscard]] auto depth() const noexcept { return depths_; }
    [[nodiscard]] auto position_offset() const noexcept { return offsets_; }
    [[nodiscard]] auto verify_indices() const noexcept { return order_; }

    // For a valid node ID. Siblings are in ascending ID order.
    [[nodiscard]] NodeId first_child(NodeId id) const noexcept {
        return first_[static_cast<std::size_t>(id)];
    }
    [[nodiscard]] NodeId next_sibling(NodeId id) const noexcept {
        return next_[static_cast<std::size_t>(id)];
    }

    [[nodiscard]] std::size_t words_per_row() const noexcept { return (size() + 63) / 64; }
    // Row i, bit j (least significant first) marks j as visible to i.
    // By default the diagonal is clear. All padding bits are cleared.
    [[nodiscard]] Status build_mask(std::span<std::uint64_t> mask,
                                    bool include_self = false) const noexcept;

private:
    NodeId root_ = no_node;
    std::span<const NodeId> parents_, depths_, offsets_, order_, first_, next_;
    std::span<const TokenId> tokens_;
};

// Philox4x32-10. The seed keys the permutation, the stream selects the high
// 64 counter bits, and the low 64 bits count blocks starting at zero.
class Philox {
public:
    explicit Philox(std::uint64_t seed, std::uint64_t stream = 0) noexcept
        : seed_(seed), stream_(stream) {}
    [[nodiscard]] std::uint32_t next_u32() noexcept;
    [[nodiscard]] double uniform() noexcept;  // [0, 1), 53 random bits

private:
    std::uint64_t seed_, stream_, block_ = 0;
    std::array<std::uint32_t, 4> words_{};
    std::size_t cursor_ = 4;
};

// Supply space for N-1 accepted node IDs and N tokens (including the bonus).
// Only the written prefixes are meaningful on success.
struct Path {
    std::span<NodeId> nodes;
    std::span<TokenId> tokens;
};

struct Result {
    Status status;
    std::size_t accepted = 0;
    TokenId bonus = -1;
};

// All matrices are row-major [tree.size(), vocab] indexed by original ID.
// Target row i predicts the token AFTER node i. On ties, prefer the lowest
// token ID, then the lexicographically first of equally long matching paths.
[[nodiscard]] Result verify_greedy(const DraftTree& tree, std::size_t vocab,
                                   std::span<const float> target_logits, Path out) noexcept;

// Rows contain nonnegative, temperature-adjusted weights. Proposal row i
// must be the conditional law used to draw token i, given earlier siblings.
// The root proposal row is unused. For fixed children pass an empty matrix
// to treat each proposal as a point mass. Scratch needs vocab doubles.
[[nodiscard]] Result verify_stochastic(const DraftTree& tree, std::size_t vocab,
                                       std::span<const double> target,
                                       std::span<const double> proposals,
                                       Philox& random, std::span<double> scratch,
                                       Path out) noexcept;

}  // namespace spec_verify
