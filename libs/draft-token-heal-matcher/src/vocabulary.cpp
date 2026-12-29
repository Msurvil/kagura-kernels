#include "token_heal/vocabulary.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace token_heal {

Vocabulary::Vocabulary(std::vector<std::string> pieces) : pieces_(std::move(pieces)) {
    if (size() > missing) {
        throw std::length_error("Too many vocabulary entries");
    }
    order_.resize(size());
    std::iota(order_.begin(), order_.end(), TokenId{0});
    std::sort(order_.begin(), order_.end(), [this](TokenId a, TokenId b) {
        const int cmp = pieces_[a].compare(pieces_[b]);
        return cmp < 0 || (cmp == 0 && a < b);
    });

    // In sorted order only the suffix beyond the previous common prefix
    // creates nodes. Reserve exactly that many, even with duplicate pieces.
    std::size_t node_count = 1;
    std::string_view previous;
    for (auto id : order_) {
        const auto& piece = pieces_[id];
        std::size_t shared = 0;
        while (shared < previous.size() && shared < piece.size() && previous[shared] == piece[shared]) {
            ++shared;
        }
        const auto added = piece.size() - shared;
        if (added > missing - node_count) {
            throw std::length_error("Too many trie nodes");
        }
        node_count += added;
        previous = piece;
    }
    nodes_.reserve(node_count);

    // Each prefix occupies one range of sorted IDs. Build breadth first so that
    // all children of a node are contiguous, including for very long pieces.
    nodes_.push_back({0, static_cast<Index>(size())});
    std::size_t level_end = 1;
    std::size_t depth = 0;
    for (std::size_t parent = 0; parent < nodes_.size(); ++parent) {
        if (parent == level_end) {
            level_end = nodes_.size();
            ++depth;
        }
        const auto end = nodes_[parent].end;
        auto i = nodes_[parent].begin;
        while (i < end && pieces_[order_[i]].size() == depth) {
            ++i;
        }
        nodes_[parent].first_child = static_cast<Index>(nodes_.size());
        while (i < end) {
            const auto first = i;
            const char byte = pieces_[order_[i]][depth];
            do {
                ++i;
            } while (i < end && pieces_[order_[i]][depth] == byte);
            nodes_.push_back({first, i, 0, 0, static_cast<unsigned char>(byte)});
            ++nodes_[parent].count;
        }
    }
}

Vocabulary::Index Vocabulary::child(Index node, unsigned char byte) const noexcept {
    const auto& parent = nodes_[node];
    auto lo = parent.first_child;
    auto hi = lo + parent.count;
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        const auto label = nodes_[mid].label;
        if (label == byte) {
            return mid;
        }
        if (label < byte) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return missing;
}

std::span<const TokenId> Vocabulary::terminals(Index node) const noexcept {
    const auto& n = nodes_[node];
    const auto end = n.count == 0 ? n.end : nodes_[n.first_child].begin;
    return std::span<const TokenId>{order_}.subspan(n.begin, end - n.begin);
}

std::span<const TokenId> Vocabulary::find_all_extensions(std::string_view prefix) const noexcept {
    Index node = 0;
    for (char byte : prefix) {
        node = child(node, static_cast<unsigned char>(byte));
        if (node == missing) {
            return {};
        }
    }
    const auto& n = nodes_[node];
    return std::span<const TokenId>{order_}.subspan(n.begin, n.end - n.begin);
}

void Vocabulary::clear_mask(std::span<MaskWord> out) const {
    if (out.size() != mask_words()) {
        throw std::invalid_argument("Wrong token mask size");
    }
    std::fill(out.begin(), out.end(), MaskWord{0});
}

void Vocabulary::mark(std::span<MaskWord> out, std::span<const TokenId> ids) noexcept {
    for (const auto id : ids) {
        out[id / 64] |= MaskWord{1} << (id % 64);
    }
}

void Vocabulary::write_prefix_mask(std::string_view prefix, std::span<MaskWord> out) const {
    clear_mask(out);
    mark(out, find_all_extensions(prefix));
}

} // namespace token_heal
