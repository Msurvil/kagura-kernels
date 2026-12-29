// SPDX-License-Identifier: MIT
#include "engram/hot_row_cache.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace engram {

HotRowCache::HotRowCache(std::size_t capacity, std::size_t row_bytes) : row_bytes_(row_bytes) {
    if (capacity == 0 || row_bytes == 0) {
        throw std::invalid_argument("Cache capacity and row size must be positive");
    }
    if (capacity > (Index{1} << 30) || capacity > SIZE_MAX / row_bytes) {
        throw std::length_error("Cache dimensions too large");
    }
    nodes_.resize(capacity);
    data_.resize(capacity * row_bytes);
    slots_.resize(std::max<std::size_t>(probes, std::bit_ceil(capacity * 2)), none);
    mask_ = static_cast<Index>(slots_.size() - 1);

    // A tree with k leaves needs k-1 branches. Free branches use child[0] as next.
    branches_.resize(capacity - 1);
    for (Index i = 0; i < branches_.size(); ++i) {
        branches_[i].child[0] = free_branch_;
        free_branch_ = i;
    }
}

unsigned HotRowCache::side(std::uint64_t row, unsigned bit) noexcept {
    return static_cast<unsigned>((row >> bit) & 1);
}

HotRowCache::Index HotRowCache::home(std::uint64_t row) const noexcept {
    row ^= row >> 32;
    row *= 0xd6e8feb86659fd93ULL;
    return static_cast<Index>(row ^ (row >> 32)) & mask_;
}

HotRowCache::Index HotRowCache::leaf(std::uint64_t row) const noexcept {
    Index ref = root_;
    while ((ref & branch_tag) != 0) {
        const auto& branch = branches_[ref ^ branch_tag];
        ref = branch.child[side(row, branch.bit)];
    }
    return ref;
}

HotRowCache::Index HotRowCache::find(std::uint64_t row) const noexcept {
    const Index start = home(row);
    // Deletion leaves holes. Probe through them without tombstones or shifting.
    for (Index i = 0; i < probes; ++i) {
        const Index node = slots_[(start + i) & mask_];
        if (node != none && nodes_[node].row == row) {
            return node;
        }
    }
    if (root_ != none) {
        const auto node = leaf(row);
        if (nodes_[node].row == row) {
            return node;
        }
    }
    return none;
}

void HotRowCache::insert(Index node) noexcept {
    const auto row = nodes_[node].row;
    const Index start = home(row);
    for (Index i = 0; i < probes; ++i) {
        const Index slot = (start + i) & mask_;
        if (slots_[slot] == none) {
            slots_[slot] = node;
            nodes_[node].slot = slot;
            return;
        }
    }
    nodes_[node].slot = none;
    if (root_ == none) {
        root_ = node;
        return;
    }

    // Insert above the first branch below the most significant differing bit.
    const auto difference = row ^ nodes_[leaf(row)].row;
    const auto bit = static_cast<unsigned>(std::bit_width(difference) - 1);
    auto* link = &root_;
    while ((*link & branch_tag) != 0) {
        auto& branch = branches_[*link ^ branch_tag];
        if (branch.bit < bit) {
            break;
        }
        link = &branch.child[side(row, branch.bit)];
    }
    const Index index = free_branch_;
    auto& branch = branches_[index];
    free_branch_ = branch.child[0];
    branch.bit = bit;
    const auto direction = side(row, bit);
    branch.child[direction] = node;
    branch.child[direction ^ 1] = *link;
    *link = index | branch_tag;
}

void HotRowCache::erase(Index node) noexcept {
    const auto& entry = nodes_[node];
    if (entry.slot != none) {
        slots_[entry.slot] = none;
        return;
    }
    if (root_ == node) {
        root_ = none;
        return;
    }

    // Splice out the leaf and its parent, returning the branch to the free list.
    auto* link = &root_;
    for (;;) {
        const auto index = *link ^ branch_tag;
        auto& branch = branches_[index];
        const auto direction = side(entry.row, branch.bit);
        if (branch.child[direction] == node) {
            *link = branch.child[direction ^ 1];
            branch.child[0] = free_branch_;
            free_branch_ = index;
            return;
        }
        link = &branch.child[direction];
    }
}

void HotRowCache::promote(Index node) noexcept {
    if (node == first_) {
        return;
    }
    auto& entry = nodes_[node];
    if (entry.prev != none) {
        nodes_[entry.prev].next = entry.next;
    }
    if (entry.next != none) {
        nodes_[entry.next].prev = entry.prev;
    }
    if (last_ == node) {
        last_ = entry.prev;
    }
    entry.prev = none;
    entry.next = first_;
    if (first_ != none) {
        nodes_[first_].prev = node;
    } else {
        last_ = node;
    }
    first_ = node;
}

std::span<const std::byte> HotRowCache::get(std::uint64_t row) noexcept {
    const auto node = find(row);
    if (node == none) {
        ++stats_.misses;
        return {};
    }
    ++stats_.hits;
    promote(node);
    return {data_.data() + node * row_bytes_, row_bytes_};
}

bool HotRowCache::put(std::uint64_t row, std::span<const std::byte> payload) noexcept {
    if (payload.size() != row_bytes_) {
        return false;
    }
    auto node = find(row);
    if (node == none) {
        if (size_ == capacity()) {
            node = last_;
            erase(node);
            ++stats_.evictions;
        } else {
            node = size_++;
        }
        nodes_[node].row = row;
        insert(node);
    }
    std::memmove(data_.data() + node * row_bytes_, payload.data(), row_bytes_);
    promote(node);
    return true;
}

} // namespace engram
