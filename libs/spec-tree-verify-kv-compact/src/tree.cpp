#include "spec_tree_kv/spec_tree_kv.hpp"

#include <bit>

namespace spec_tree_kv {
namespace {

constexpr Mask bit(NodeId i) noexcept {
    return static_cast<Mask>(1u << i);
}

} // namespace

Status Tree::assign(std::span<const Node> nodes) noexcept {
    if (nodes.size() > max_nodes) {
        return Status::invalid_tree;
    }
    Tree next;
    next.size_ = nodes.size();
    for (NodeId i = 0; i < nodes.size(); ++i) {
        Mask seen = 0;
        unsigned depth = 0;
        for (NodeId j = i; j != prefix; j = nodes[j].parent) {
            if (j >= nodes.size() || (seen & bit(j)) || ++depth > max_depth) {
                return Status::invalid_tree;
            }
            seen |= bit(j);
        }
        next.nodes_[i] = nodes[i];
        next.ancestors_[i] = seen;
        next.children_[row(nodes[i].parent)] |= bit(i);
    }
    *this = next;
    return Status::ok;
}

std::size_t Tree::depth(NodeId id) const noexcept {
    return static_cast<std::size_t>(std::popcount(ancestors_[id]));
}

Status verify_greedy(const Tree& tree, std::span<const Token> argmax,
                     Verification& result) noexcept {
    if (argmax.size() != tree.size() + 1) {
        return Status::invalid_shape;
    }
    // Keep all matching siblings in play, including duplicate token proposals.
    Mask frontier = tree.children(prefix);
    NodeId best = prefix;
    std::size_t longest = 0;
    while (frontier != 0) {
        const auto id = static_cast<NodeId>(std::countr_zero(frontier));
        frontier &= static_cast<Mask>(frontier - 1);
        const auto& node = tree.node(id);
        if (argmax[row(node.parent)] != node.token) {
            continue;
        }
        frontier |= tree.children(id);
        const auto depth = tree.depth(id);
        if (depth > longest || (depth == longest && id < best)) {
            best = id;
            longest = depth;
        }
    }

    result = {};
    result.length = longest;
    result.next_token = argmax[row(best)];
    for (std::size_t i = longest; i > 0; --i) {
        result.accepted[i - 1] = best;
        best = tree.node(best).parent;
    }
    return Status::ok;
}

} // namespace spec_tree_kv
