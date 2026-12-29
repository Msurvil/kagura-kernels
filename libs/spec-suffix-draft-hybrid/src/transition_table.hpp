#pragma once

#include "spec_suffix/suffix_automaton.hpp"

#include <bit>
#include <cassert>

namespace spec_suffix::detail {

// Each state's outgoing transitions form a compressed bit trie. A branch
// tests one bit, strictly decreasing from the root. Zero is the null index.
class TransitionTable {
    using Id = std::uint32_t;

    struct Node {
        Token key_or_bit;
        Id target_or_left;
        Id right; // zero for leaves
    };

public:
    explicit TransitionTable(std::size_t capacity)
        : limit_(6 * capacity + 1), nodes_(std::make_unique_for_overwrite<Node[]>(limit_)) {}

    void reset() noexcept { next_ = 1; }

    [[nodiscard]] std::size_t storage_bytes() const noexcept { return limit_ * sizeof(Node); }

    [[nodiscard]] Id find(Id root, Token key) const noexcept {
        if (!root) {
            return 0;
        }
        const Id leaf = descend(root, key);
        return nodes_[leaf].key_or_bit == key ? leaf : 0;
    }

    [[nodiscard]] Id target(Id leaf) const noexcept { return nodes_[leaf].target_or_left; }
    void redirect(Id leaf, Id destination) noexcept { nodes_[leaf].target_or_left = destination; }

    // The caller has verified that the key is absent.
    void insert(Id& root, Token key, Id destination) noexcept {
        const Id leaf = allocate({key, destination, 0});
        if (!root) {
            root = leaf;
            return;
        }
        const Token bit = std::bit_floor(key ^ nodes_[descend(root, key)].key_or_bit);
        assert(bit != 0);
        Id* link = &root;
        while (nodes_[*link].right && nodes_[*link].key_or_bit > bit) {
            Node& node = nodes_[*link];
            link = (key & node.key_or_bit) ? &node.right : &node.target_or_left;
        }
        *link = (key & bit) ? allocate({bit, *link, leaf}) : allocate({bit, leaf, *link});
    }

    // A clone can later diverge from the original state. Every copied leaf
    // represents a distinct, permanent SAM edge, so total copying is linear.
    [[nodiscard]] Id copy(Id root) noexcept {
        if (!root) {
            return 0;
        }
        Node node = nodes_[root];
        if (node.right) {
            node.target_or_left = copy(node.target_or_left);
            node.right = copy(node.right);
        }
        return allocate(node);
    }

private:
    [[nodiscard]] Id descend(Id id, Token key) const noexcept {
        while (nodes_[id].right) {
            const Node& node = nodes_[id];
            id = (key & node.key_or_bit) ? node.right : node.target_or_left;
        }
        return id;
    }

    Id allocate(Node node) noexcept {
        assert(next_ < limit_);
        nodes_[next_] = node;
        return next_++;
    }

    // Fewer than 3n SAM edges, each requiring at most a leaf and a branch.
    std::size_t limit_;
    std::unique_ptr<Node[]> nodes_;
    Id next_{1};
};

} // namespace spec_suffix::detail
