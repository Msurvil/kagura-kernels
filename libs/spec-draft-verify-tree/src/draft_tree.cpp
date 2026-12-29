// SPDX-License-Identifier: MIT
#include <spec_draft_verify_tree/spec_draft_verify_tree.hpp>

#include <algorithm>
#include <limits>

namespace spec_verify {

Status DraftTree::build(std::span<const NodeId> parent_id,
                        std::span<const TokenId> token_id,
                        std::span<NodeId> workspace, NodeId position_base) noexcept {
    *this = {};
    constexpr auto max_id = std::numeric_limits<NodeId>::max();
    const auto n = parent_id.size();
    if (n == 0 || n > static_cast<std::size_t>(max_id) || token_id.size() != n) {
        return Status::invalid_tree;
    }
    if (position_base < 0) {
        return Status::invalid_position;
    }
    if (workspace.size() / storage_per_node < n) {
        return Status::buffer_too_small;
    }
    auto depths = workspace.first(n);
    auto offsets = workspace.subspan(n, n);
    auto order = workspace.subspan(2 * n, n);
    auto first = workspace.subspan(3 * n, n);
    auto next = workspace.subspan(4 * n, n);

    // Prepend in reverse ID order so that traversal preserves proposal order.
    std::fill(first.begin(), first.end(), no_node);
    NodeId root = no_node;
    for (std::size_t end = n; end != 0; --end) {
        const auto i = end - 1;
        const auto parent = parent_id[i];
        if (parent == no_node) {
            if (root != no_node) {
                return Status::invalid_tree;
            }
            root = static_cast<NodeId>(i);
            next[i] = no_node;
            continue;
        }
        const auto p = static_cast<std::size_t>(parent);
        if (p >= n || p == i) {
            return Status::invalid_tree;
        }
        if (token_id[i] < 0) {
            return Status::invalid_token;
        }
        next[i] = first[p];
        first[p] = static_cast<NodeId>(i);
    }
    if (root == no_node) {
        return Status::invalid_tree;
    }

    // The output permutation doubles as a FIFO. A component containing a
    // cycle is unreachable from the unique root in a single-parent graph.
    order[0] = root;
    depths[static_cast<std::size_t>(root)] = 0;
    offsets[static_cast<std::size_t>(root)] = position_base;
    std::size_t count = 1;
    for (std::size_t head = 0; head < count; ++head) {
        const auto p = static_cast<std::size_t>(order[head]);
        auto child = first[p];
        while (child != no_node) {
            if (offsets[p] == max_id) {
                return Status::invalid_position;
            }
            const auto i = static_cast<std::size_t>(child);
            depths[i] = depths[p] + 1;
            offsets[i] = offsets[p] + 1;
            order[count++] = child;
            child = next[i];
        }
    }
    if (count != n) {
        return Status::invalid_tree;
    }

    root_ = root;
    parents_ = parent_id;
    tokens_ = token_id;
    depths_ = depths;
    offsets_ = offsets;
    order_ = order;
    first_ = first;
    next_ = next;
    return Status::ok;
}

Status DraftTree::build_mask(std::span<std::uint64_t> mask, bool include_self) const noexcept {
    const auto width = words_per_row();
    if (size() == 0) {
        return Status::invalid_tree;
    }
    if (mask.size() / width < size()) {
        return Status::buffer_too_small;
    }
    for (const auto id : order_) {
        const auto i = static_cast<std::size_t>(id);
        auto row = mask.subspan(i * width, width);
        if (id == root_) {
            std::fill(row.begin(), row.end(), std::uint64_t{0});
            if (!include_self) {
                continue;
            }
        } else {
            const auto p = static_cast<std::size_t>(parents_[i]);
            const auto inherited = mask.subspan(p * width, width);
            std::copy(inherited.begin(), inherited.end(), row.begin());
        }
        const auto bit = include_self ? i : static_cast<std::size_t>(parents_[i]);
        row[bit / 64] |= std::uint64_t{1} << (bit % 64);
    }
    return Status::ok;
}

}  // namespace spec_verify
