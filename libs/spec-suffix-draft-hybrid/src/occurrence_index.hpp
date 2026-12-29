#pragma once

#include "spec_suffix/suffix_automaton.hpp"

#include <array>
#include <cassert>

namespace spec_suffix::detail {

// Keep the suffix-link tree in Euler order. One weighted opening marker per
// non-clone state represents one indexed end position. An interval sum then
// gives the exact size of a state's end-position set, including overlaps.
class OccurrenceIndex {
    using Id = std::uint32_t;
    static constexpr Id weight_bit = Id{1} << 31;
    static constexpr Id fanout = 16;
    static constexpr Id half = fanout / 2;
    static_assert(SuffixAutomaton::max_capacity <= weight_bit / 8);

    struct Block {
        Id parent;
        Id weight;
        Id size;
        bool leaf;
        std::array<Id, fanout> entries;
    };

    static constexpr Id open(Id state) noexcept { return 2 * state; }
    static constexpr Id close(Id state) noexcept { return 2 * state + 1; }
    static constexpr Id marker(Id entry) noexcept { return entry & ~weight_bit; }

public:
    explicit OccurrenceIndex(std::size_t capacity)
        : markers_(4 * capacity), limit_(markers_ / (half - 1) + 4),
          location_(std::make_unique_for_overwrite<Id[]>(markers_)),
          blocks_(std::make_unique_for_overwrite<Block[]>(limit_)) {}

    void reset() noexcept {
        next_ = 1;
        const Id root = allocate(0, true);
        append(root, open(0));
        append(root, close(0));
    }

    void add_leaf(Id state, Id parent) noexcept {
        insert(close(parent), open(state) | weight_bit, false);
        insert(close(parent), close(state), false);
    }

    // Splitting a suffix link just wraps the existing child's entire subtree.
    void wrap(Id clone, Id child) noexcept {
        insert(open(child), open(clone), false);
        insert(close(child), close(clone), true);
    }

    [[nodiscard]] Id count(Id state) const noexcept {
        return rank(close(state)) - rank(open(state));
    }

    [[nodiscard]] std::size_t storage_bytes() const noexcept {
        return markers_ * sizeof(Id) + limit_ * sizeof(Block);
    }

private:
    Id allocate(Id parent, bool leaf) noexcept {
        assert(next_ < limit_);
        Block& block = blocks_[next_];
        block.parent = parent;
        block.weight = 0;
        block.size = 0;
        block.leaf = leaf;
        return next_++;
    }

    [[nodiscard]] Id weight(bool leaf, Id entry) const noexcept {
        return leaf ? entry >> 31 : blocks_[entry].weight;
    }

    void attach(Id block, Id entry) noexcept {
        if (blocks_[block].leaf) {
            assert(marker(entry) < markers_);
            location_[marker(entry)] = block;
        } else {
            blocks_[entry].parent = block;
        }
    }

    void append(Id id, Id entry) noexcept {
        Block& block = blocks_[id];
        block.entries[block.size++] = entry;
        block.weight += weight(block.leaf, entry);
        attach(id, entry);
    }

    // Internal block IDs fit below weight_bit too.
    static Id position(const Block& block, Id target) noexcept {
        Id i = 0;
        while (i < block.size && marker(block.entries[i]) != target) {
            ++i;
        }
        assert(i < block.size);
        return i;
    }

    static void place(Block& block, Id pos, Id entry) noexcept {
        assert(block.size < fanout);
        for (Id i = block.size; i > pos; --i) {
            block.entries[i] = block.entries[i - 1];
        }
        block.entries[pos] = entry;
        ++block.size;
    }

    void insert(Id anchor, Id entry, bool after) noexcept {
        Id id = location_[anchor];
        Block& leaf = blocks_[id];
        place(leaf, position(leaf, anchor) + static_cast<Id>(after), entry);
        attach(id, entry);
        if (entry & weight_bit) {
            for (Id ancestor = id; ancestor; ancestor = blocks_[ancestor].parent) {
                ++blocks_[ancestor].weight;
            }
        }
        while (blocks_[id].size == fanout) {
            Block& left = blocks_[id];
            const Id parent = left.parent;
            const Id right = allocate(parent, left.leaf);
            for (Id i = half; i < fanout; ++i) {
                append(right, left.entries[i]);
            }
            left.size = half;
            left.weight -= blocks_[right].weight;
            if (!parent) {
                const Id root = allocate(0, false);
                append(root, id);
                append(root, right);
                return;
            }
            // The parent total already includes both halves.
            Block& above = blocks_[parent];
            place(above, position(above, id) + 1, right);
            id = parent;
        }
    }

    [[nodiscard]] Id rank(Id target) const noexcept {
        Id sum = 0;
        for (Id id = location_[target]; id; id = blocks_[id].parent) {
            const Block& block = blocks_[id];
            for (Id i = 0; i < block.size && marker(block.entries[i]) != target; ++i) {
                sum += weight(block.leaf, block.entries[i]);
            }
            target = id;
        }
        return sum;
    }

    // With M markers and B blocks, M + B - 1 entries fill all blocks.
    // Every non-root block has at least 8 entries, giving B <= M/7 + 1.
    // M <= 2^30 bounds the entire tree to ten levels, including leaves.
    std::size_t markers_;
    std::size_t limit_;
    std::unique_ptr<Id[]> location_;
    std::unique_ptr<Block[]> blocks_;
    Id next_{};
};

} // namespace spec_suffix::detail
