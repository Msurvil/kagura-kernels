#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace draft_tree {

inline constexpr std::size_t max_nodes = 64;
using NodeId = std::uint8_t;
using Parent = std::int32_t;
using Token = std::int32_t;
using Position = std::int64_t;
using Slot = std::uint32_t;

enum class Error {
    none,
    invalid_size,
    size_mismatch,
    invalid_root,
    invalid_parent,
    not_topological,
    position_overflow,
    buffer_too_small,
    invalid_probability,
};

struct AcceptedPath {
    Error error = Error::none;
    std::size_t count = 0;
    // Only [0, count) is part of the path. The bonus has no draft KV slot.
    std::array<NodeId, max_nodes> accepted_node_ids{};
    std::array<Token, max_nodes> accepted_tokens{};
    std::array<Slot, max_nodes> kv_gather_indices{};
    Token bonus_token{};
};

class Tree {
public:
    // Root 0 has parent -1. Every other parent must precede its child.
    // A failed build leaves the previous tree intact.
    [[nodiscard]] Error build(std::span<const Parent> parents,
                              std::span<const Token> tokens,
                              Position base_pos = 0) noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::span<const Parent> parents() const noexcept {
        return {parents_.data(), size_};
    }
    [[nodiscard]] std::span<const Token> tokens() const noexcept {
        return {tokens_.data(), size_};
    }
    [[nodiscard]] std::span<const std::uint64_t> causal_mask() const noexcept {
        return {mask_.data(), size_};
    }
    [[nodiscard]] std::span<const NodeId> depths() const noexcept {
        return {depths_.data(), size_};
    }
    [[nodiscard]] std::span<const NodeId> position_offsets() const noexcept {
        return depths();
    }
    [[nodiscard]] std::span<const Position> position_ids() const noexcept {
        return {positions_.data(), size_};
    }
    // Inclusive, root first. An out-of-range node has an empty chain.
    [[nodiscard]] std::span<const NodeId> parent_chain(std::size_t node) const noexcept;

    // Write the first size()*size() entries in row-major (query, key) order.
    [[nodiscard]] Error expand_mask(std::span<bool> out) const noexcept;
    [[nodiscard]] Error expand_additive_mask(std::span<float> out) const noexcept;

    // target_tokens[i] predicts the token AFTER i. Without a root prediction,
    // the root is already verified. Ties favor the lowest terminal node ID.
    // kv_slots, when present, maps each node to a source slot in the draft cache.
    [[nodiscard]] AcceptedPath extract_accepted_path(
        std::span<const Token> target_tokens,
        std::span<const Slot> kv_slots = {},
        std::optional<Token> root_prediction = std::nullopt) const noexcept;

private:
    std::size_t size_ = 0;
    std::array<Parent, max_nodes> parents_{};
    std::array<Token, max_nodes> tokens_{};
    std::array<std::uint64_t, max_nodes> mask_{};
    std::array<NodeId, max_nodes> depths_{};
    std::array<Position, max_nodes> positions_{};
    // Node i can have at most i ancestors, so row i needs only i + 1 IDs.
    std::array<NodeId, max_nodes * (max_nodes + 1) / 2> chains_{};
};

} // namespace draft_tree
