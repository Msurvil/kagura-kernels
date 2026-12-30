#pragma once

#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <vector>

namespace prefix_router::detail {

using Index = std::uint32_t;
inline constexpr Index leaf_bit = Index{1} << 31;

template<std::size_t Words>
using Key = std::array<std::uint64_t, Words>;

// A forest of compressed binary radix trees. Roots and edges are either zero,
// a branch index, or a tagged record index. Only the caller owns the keys.
// Split positions strictly increase on a path, bounding work by the key width.
class RadixForest {
    struct Branch {
        Index child[2]{};
        Index split{};
    };
    std::vector<Branch> branches_;
    Index next_ = 1;
    Index free_{};

    template<class K>
    static Index direction(const K& key, Index bit) noexcept {
        return static_cast<Index>((key[bit / 64] >> (63 - bit % 64)) & 1);
    }

    static bool branch(Index edge) noexcept { return edge && edge < leaf_bit; }

    Index allocate() noexcept {
        if (!free_) {
            assert(next_ < branches_.size());
            return next_++;
        }
        const auto index = free_;
        free_ = branches_[index].child[0];
        return index;
    }

public:
    explicit RadixForest(std::size_t leaves) : branches_(leaves + 1) {}

    // Returns a candidate. An exact lookup must also compare its key.
    template<class K>
    Index probe(Index root, const K& key) const noexcept {
        while (branch(root)) {
            const auto& b = branches_[root];
            root = b.child[direction(key, b.split)];
        }
        return root & ~leaf_bit;
    }

    Index first(Index root) const noexcept {
        while (branch(root)) {
            root = branches_[root].child[0];
        }
        return root & ~leaf_bit;
    }

    // Callers ensure uniqueness and erase a record before changing its key.
    template<class KeyOf>
    void insert(Index& root, Index id, KeyOf key_of) noexcept {
        if (!root) {
            root = id | leaf_bit;
            return;
        }
        const auto key = key_of(id);
        const auto other = key_of(probe(root, key));
        Index word = 0;
        while (word < key.size() && key[word] == other[word]) {
            ++word;
        }
        assert(word < key.size());
        const auto split = word * 64 + static_cast<Index>(std::countl_zero(key[word] ^ other[word]));
        auto* edge = &root;
        while (branch(*edge) && branches_[*edge].split < split) {
            auto& b = branches_[*edge];
            edge = &b.child[direction(key, b.split)];
        }
        const auto index = allocate();
        auto& b = branches_[index];
        b.split = split;
        const auto side = direction(key, split);
        b.child[side] = id | leaf_bit;
        b.child[1 - side] = *edge;
        *edge = index;
    }

    template<class K>
    void erase(Index& root, const K& key) noexcept {
        auto* edge = &root;
        if (!branch(*edge)) {
            assert(*edge);
            *edge = 0;
            return;
        }
        for (;;) {
            const Index index = *edge;
            auto& b = branches_[index];
            const auto side = direction(key, b.split);
            if (!branch(b.child[side])) {
                *edge = b.child[1 - side];
                b.child[0] = free_;
                free_ = index;
                return;
            }
            edge = &b.child[side];
        }
    }
};

} // namespace prefix_router::detail
