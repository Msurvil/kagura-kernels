// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <limits>
#include <vector>

namespace tier_cache::detail {

using Id = std::uint32_t;
inline constexpr Id nil = std::numeric_limits<Id>::max();

inline constexpr std::uint64_t mix(std::uint64_t x) noexcept {
    x ^= x >> 31;
    x *= 0x9e3779b185ebca87ULL;
    x ^= x >> 27;
    x *= 0xd6e8feb86659fd93ULL;
    return x ^ (x >> 32);
}

// Compressed binary radix tree for the rare case of a full probe neighborhood.
// Branch masks strictly decrease along a path, so depth is at most 64.
// Each new leaf needs at most one additional branch.
class Overflow {
    struct Node {
        std::uint64_t value; // branch mask or leaf key
        Id left;             // zero child, leaf payload or next free node
        Id right;            // one child, nil for a leaf

        Id& child(std::uint64_t key) noexcept { return key & value ? right : left; }
    };
    std::vector<Node> nodes_;
    Id root_ = nil;
    Id free_ = nil;
    Id used_ = 0;

    Id make(Node node) noexcept {
        Id id = free_;
        if (id == nil) {
            id = used_++;
            assert(id < nodes_.size());
        } else {
            free_ = nodes_[id].left;
        }
        nodes_[id] = node;
        return id;
    }

    void release(Id id) noexcept {
        nodes_[id].left = free_;
        free_ = id;
    }

    bool check_subtree(Id pos, std::uint64_t allowed, Id& leaves) const noexcept {
        if (pos >= used_ || !leaves) return false;
        const auto& node = nodes_[pos];
        if (node.right == nil) {
            --leaves;
            return node.left != nil;
        }
        if (!std::has_single_bit(node.value) || !(node.value & allowed)) return false;
        return check_subtree(node.left, node.value - 1, leaves) &&
               check_subtree(node.right, node.value - 1, leaves);
    }

public:
    explicit Overflow(Id limit) : nodes_(2 * limit) {}

    bool valid(Id leaves) const noexcept {
        if (root_ == nil) return leaves == 0;
        return check_subtree(root_, ~std::uint64_t{0}, leaves) && leaves == 0;
    }

    Id find(std::uint64_t key) const noexcept {
        if (root_ == nil) return nil;
        Id pos = root_;
        while (nodes_[pos].right != nil) {
            const auto& branch = nodes_[pos];
            pos = key & branch.value ? branch.right : branch.left;
        }
        return nodes_[pos].value == key ? nodes_[pos].left : nil;
    }

    void insert(std::uint64_t key, Id id) noexcept {
        const Id leaf = make({key, id, nil});
        if (root_ == nil) {
            root_ = leaf;
            return;
        }
        Id pos = root_;
        while (nodes_[pos].right != nil) pos = nodes_[pos].child(key);
        const auto split = std::bit_floor(nodes_[pos].value ^ key);
        assert(split != 0);
        Id* link = &root_;
        while (nodes_[*link].right != nil && nodes_[*link].value > split) {
            link = &nodes_[*link].child(key);
        }
        const Id old = *link;
        *link = key & split ? make({split, old, leaf}) : make({split, leaf, old});
    }

    void erase(std::uint64_t key) noexcept {
        Id* link = &root_;
        Id* parent = nullptr;
        while (nodes_[*link].right != nil) {
            parent = link;
            link = &nodes_[*link].child(key);
        }
        const Id leaf = *link;
        assert(nodes_[leaf].value == key);
        if (parent) {
            const Id branch = *parent;
            const auto& node = nodes_[branch];
            *parent = node.left == leaf ? node.right : node.left;
            release(branch);
        } else {
            root_ = nil;
        }
        release(leaf);
    }
};

// A home's bitmap names exactly its occupied offsets in a circular 32-cell
// neighborhood. Deletions leave reusable holes without tombstones or shifting.
class Directory {
    struct Cell {
        std::uint64_t key = 0;
        Id id = nil;
        std::uint32_t offsets = 0; // belongs to this home, independent of its occupant
    };
    std::vector<Cell> cells_;
    Id mask_;
    Overflow overflow_;
    Id size_ = 0;

    Id home(std::uint64_t hash) const noexcept { return static_cast<Id>(hash) & mask_; }

public:
    explicit Directory(Id limit)
        : cells_(std::bit_ceil(std::max(32u, 2u * limit))),
          mask_(static_cast<Id>(cells_.size() - 1)), overflow_(limit) {}

    [[nodiscard]] Id size() const noexcept { return size_; }

    // Cross-check physical occupants against the home bitmaps, including
    // stale bits that would not be detected by successful lookups alone.
    [[nodiscard]] bool valid() const noexcept {
        Id occupied = 0;
        std::uint64_t bits = 0;
        for (Id i = 0; i < cells_.size(); ++i) {
            const auto& cell = cells_[i];
            bits += static_cast<Id>(std::popcount(cell.offsets));
            if (cell.id == nil) continue;
            ++occupied;
            const Id start = home(mix(cell.key));
            const Id offset = (i - start) & mask_;
            if (offset >= 32 || !(cells_[start].offsets & (1u << offset))) return false;
        }
        return occupied == bits && occupied <= size_ && overflow_.valid(size_ - occupied);
    }

    [[nodiscard]] Id find(std::uint64_t key, std::uint64_t hash) const noexcept {
        const Id start = home(hash);
        for (auto bits = cells_[start].offsets; bits; bits &= bits - 1) {
            const auto& cell = cells_[(start + static_cast<Id>(std::countr_zero(bits))) & mask_];
            if (cell.key == key) return cell.id;
        }
        return overflow_.find(key);
    }

    // The caller has already ruled out a duplicate.
    void insert(std::uint64_t key, std::uint64_t hash, Id id) noexcept {
        ++size_;
        const Id start = home(hash);
        for (Id offset = 0; offset < 32; ++offset) {
            auto& cell = cells_[(start + offset) & mask_];
            if (cell.id == nil) {
                cell.key = key;
                cell.id = id;
                cells_[start].offsets |= 1u << offset;
                return;
            }
        }
        overflow_.insert(key, id);
    }

    void erase(std::uint64_t key, std::uint64_t hash) noexcept {
        --size_;
        const Id start = home(hash);
        for (auto bits = cells_[start].offsets; bits; bits &= bits - 1) {
            auto& cell = cells_[(start + static_cast<Id>(std::countr_zero(bits))) & mask_];
            if (cell.key == key) {
                cell.id = nil;
                cells_[start].offsets ^= bits & (0u - bits);
                return;
            }
        }
        overflow_.erase(key);
    }
};

} // namespace tier_cache::detail
