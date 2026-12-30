#include "traj_packer/packing.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace traj_packer {

FfdPlanner::FfdPlanner(std::uint32_t context, std::size_t capacity)
    : context_(context), capacity_(capacity) {
    if (!supported_context(context) || capacity == 0) {
        throw std::invalid_argument("invalid FFD context or capacity");
    }
    // Rounding up to a power of two and storing internal nodes costs < 4N.
    if (capacity > tree_.max_size() / 4 || capacity > placements_.max_size()) {
        throw std::length_error("FFD capacity exceeds addressable storage");
    }
    tree_.resize(2 * std::bit_ceil(capacity));
    placements_.reserve(capacity);
}

std::span<const Placement> FfdPlanner::plan(std::span<const std::uint32_t> lengths) {
    if (lengths.size() > capacity_) throw std::length_error("FFD window overflow");
    placements_.clear();
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        if (lengths[i] == 0 || lengths[i] > context_) {
            throw std::invalid_argument("document length outside context");
        }
        placements_.push_back({i, 0, 0});
    }
    std::sort(placements_.begin(), placements_.end(), [lengths](const auto& a, const auto& b) {
        const auto left = lengths[a.index];
        const auto right = lengths[b.index];
        return left == right ? a.index < b.index : left > right;
    });

    // Leaves represent bins in creation order, including unopened empty bins.
    // Each internal node holds the largest free space in its subtree.
    const auto base = std::bit_ceil(lengths.size());
    std::fill_n(tree_.begin(), 2 * base, context_);
    for (auto& item : placements_) {
        const auto length = lengths[item.index];
        std::size_t node = 1;
        while (node < base) {
            node *= 2;
            if (tree_[node] < length) ++node;
        }
        item.bin = node - base;
        item.offset = context_ - tree_[node];
        tree_[node] -= length;
        while (node > 1) {
            node /= 2;
            tree_[node] = std::max(tree_[2 * node], tree_[2 * node + 1]);
        }
    }

    // Group documents so the emitter only needs storage for one padded bin.
    std::sort(placements_.begin(), placements_.end(), [](const auto& a, const auto& b) {
        return a.bin == b.bin ? a.offset < b.offset : a.bin < b.bin;
    });
    return placements_;
}

} // namespace traj_packer
