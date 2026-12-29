#include <draft_tree/tree.hpp>

#include "validation.hpp"

#include <algorithm>
#include <limits>

namespace draft_tree {
namespace {

constexpr std::uint64_t bit(std::size_t node) noexcept {
    return std::uint64_t{1} << node;
}

constexpr std::size_t chain_start(std::size_t node) noexcept {
    return node * (node + 1) / 2;
}

template<class T>
Error expand(std::span<const std::uint64_t> rows, std::span<T> out,
             T allowed, T blocked) noexcept {
    const auto n = rows.size();
    if (n == 0) {
        return Error::invalid_size;
    }
    if (out.size() < n * n) {
        return Error::buffer_too_small;
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            out[i * n + j] = (rows[i] & bit(j)) != 0 ? allowed : blocked;
        }
    }
    return Error::none;
}

} // namespace

Error Tree::build(std::span<const Parent> parents, std::span<const Token> tokens,
                  Position base_pos) noexcept {
    const auto n = parents.size();
    if (n == 0 || n > max_nodes) {
        return Error::invalid_size;
    }
    if (tokens.size() != n) {
        return Error::size_mismatch;
    }

    std::array<NodeId, max_nodes> depths;
    for (std::size_t i = 0; i < n; ++i) {
        const auto parent = parents[i];
        const auto status = detail::check_parent(i, parent, n);
        if (status != Error::none) {
            return status;
        }
        depths[i] = i == 0 ? NodeId{0}
                           : static_cast<NodeId>(depths[static_cast<std::size_t>(parent)] + 1);
        if (base_pos > std::numeric_limits<Position>::max() - depths[i]) {
            return Error::position_overflow;
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        const auto parent = parents[i];
        tokens_[i] = tokens[i];
        parents_[i] = parent;
        depths_[i] = depths[i];
        positions_[i] = base_pos + depths[i];
        mask_[i] = bit(i);
        auto* chain = chains_.data() + chain_start(i);
        if (i != 0) {
            const auto p = static_cast<std::size_t>(parent);
            mask_[i] |= mask_[p];
            std::copy_n(chains_.data() + chain_start(p), depths[i], chain);
        }
        chain[depths[i]] = static_cast<NodeId>(i);
    }
    size_ = n;
    return Error::none;
}

std::span<const NodeId> Tree::parent_chain(std::size_t node) const noexcept {
    if (node >= size_) {
        return {};
    }
    return {chains_.data() + chain_start(node), std::size_t{1} + depths_[node]};
}

Error Tree::expand_mask(std::span<bool> out) const noexcept {
    return expand(causal_mask(), out, true, false);
}

Error Tree::expand_additive_mask(std::span<float> out) const noexcept {
    static_assert(std::numeric_limits<float>::has_infinity);
    return expand(causal_mask(), out, 0.0f, -std::numeric_limits<float>::infinity());
}

AcceptedPath Tree::extract_accepted_path(std::span<const Token> target_tokens,
                                         std::span<const Slot> kv_slots,
                                         std::optional<Token> root_prediction) const noexcept {
    AcceptedPath path;
    if (size_ == 0) {
        path.error = Error::invalid_size;
        return path;
    }
    if (target_tokens.size() != size_ || (!kv_slots.empty() && kv_slots.size() != size_)) {
        path.error = Error::size_mismatch;
        return path;
    }
    if (root_prediction && *root_prediction != tokens_[0]) {
        path.bonus_token = *root_prediction;
        return path;
    }

    // Multiple siblings can carry the same token. Keep every verified prefix
    // reachable until we know which one leads to the deepest match.
    std::uint64_t verified = bit(0);
    std::size_t best = 0;
    for (std::size_t i = 1; i < size_; ++i) {
        const auto p = static_cast<std::size_t>(parents_[i]);
        if ((verified & bit(p)) != 0 && target_tokens[p] == tokens_[i]) {
            verified |= bit(i);
            if (depths_[i] > depths_[best]) {
                best = i;
            }
        }
    }

    const auto chain = parent_chain(best);
    path.count = chain.size();
    for (std::size_t i = 0; i < path.count; ++i) {
        const auto id = chain[i];
        path.accepted_node_ids[i] = id;
        path.accepted_tokens[i] = tokens_[id];
        path.kv_gather_indices[i] = kv_slots.empty() ? static_cast<Slot>(id) : kv_slots[id];
    }
    path.bonus_token = target_tokens[best];
    return path;
}

} // namespace draft_tree
