#pragma once

#include "spec_tree_kv/plan.hpp"

#include <span>

namespace spec_tree_kv {

using Token = std::uint32_t;
using Mask = std::uint16_t;
inline constexpr NodeId prefix = 0xff;

// Target row zero predicts the first draft token. Each node predicts its children.
constexpr std::size_t row(NodeId parent) noexcept {
    return parent == prefix ? 0 : static_cast<std::size_t>(parent) + 1;
}

struct Node {
    NodeId parent;
    Token token;
};

class Tree {
public:
    // Nodes may be in any order. Siblings are proposed in increasing index order.
    Status assign(std::span<const Node> nodes) noexcept;
    std::size_t size() const noexcept { return size_; }
    const Node& node(NodeId id) const noexcept { return nodes_[id]; }
    Mask ancestors(NodeId id) const noexcept { return ancestors_[id]; } // Includes self.
    Mask children(NodeId parent) const noexcept { return children_[row(parent)]; }
    std::size_t depth(NodeId id) const noexcept;

private:
    std::array<Node, max_nodes> nodes_{};
    std::array<Mask, max_nodes> ancestors_{};
    std::array<Mask, max_nodes + 1> children_{};
    std::size_t size_{};
};

struct Verification {
    std::array<NodeId, max_depth> accepted{};
    std::size_t length{};
    Token next_token{}; // Correction or leaf bonus, without a draft KV slot.

    std::span<const NodeId> path() const noexcept { return {accepted.data(), length}; }
};

// One target argmax per row. Equal-length paths break ties by lowest final node ID.
Status verify_greedy(const Tree& tree, std::span<const Token> argmax,
                     Verification& result) noexcept;

class Philox {
public:
    // Philox4x32-10, with a 64-bit block counter and a 64-bit stream ID.
    explicit Philox(std::uint64_t seed, std::uint64_t stream = 0) noexcept
        : seed_(seed), stream_(stream) {}
    std::uint32_t next() noexcept;
    double uniform() noexcept; // [0, 1), 53 bits

private:
    std::uint64_t seed_;
    std::uint64_t stream_;
    std::uint64_t counter_{};
    std::array<std::uint32_t, 4> block_{};
    std::size_t index_{4};
};

// Row-major weights. Q[i] is the actual conditional law used to draw node i.
// Supply one disjoint scratch row. Failure leaves the result and RNG unchanged.
Status verify_stochastic(const Tree& tree, std::size_t vocab,
                         std::span<const double> targets,
                         std::span<const double> proposals,
                         std::span<double> scratch, Philox& rng,
                         Verification& result) noexcept;

// Draft slot i belongs to node i. Occupancy is one byte per physical slot.
// The caller owns [0, prefix_slots) and reserves the next accepted.size() slots.
Status plan_compaction(std::size_t prefix_slots, std::span<const Slot> draft,
                       std::span<const NodeId> accepted,
                       std::span<const std::uint8_t> occupied,
                       CompactionPlan& result) noexcept;

Status compact_kv_slots(std::span<std::byte> pool, std::size_t slot_bytes,
                        const CompactionPlan& plan) noexcept;

// Publish once, after all layers (including any device work) have completed.
Status commit_slots(std::span<std::uint8_t> occupied,
                    const CompactionPlan& plan) noexcept;

} // namespace spec_tree_kv
