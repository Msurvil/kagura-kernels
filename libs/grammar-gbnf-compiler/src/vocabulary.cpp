// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <utility>

namespace gbnf::detail {

struct Trie {
    // Node 0 is the root. Child and sibling links use 0 for end of list.
    // Token links are one-based so duplicates can share a terminal node.
    struct Node {
        Index child = 0;
        Index sibling = 0;
        Index token = 0;
        std::uint8_t byte = 0;
    };
    std::vector<Node> nodes{Node{}};
    std::vector<Index> next_token;

    template<class String>
    explicit Trie(std::span<const String> tokens) {
        next_token.reserve(tokens.size());
        for (const auto& token : tokens) {
            Index parent = 0;
            for (char c : token) {
                const auto byte = static_cast<std::uint8_t>(c);
                Index child = nodes[parent].child;
                while (child && nodes[child].byte != byte) child = nodes[child].sibling;
                if (!child) {
                    child = checked_index(nodes.size());
                    nodes.push_back({0, nodes[parent].child, 0, byte});
                    nodes[parent].child = child;
                }
                parent = child;
            }
            next_token.push_back(nodes[parent].token);
            nodes[parent].token = checked_index(next_token.size());
        }
    }
};

// A bounded, per-mask cache of transitions between identical frontiers.
// ID 0 means uncached. Once full, the DFS can continue in its scratch space.
class Transitions {
public:
    explicit Transitions(const Frontier& initial) { entries_.push_back({initial}); }

    struct Level {
        Index child = 0;
        std::uint8_t id = 0;
        Frontier scratch;
    };

    bool advance(const Program& program, const Level& from, std::uint8_t byte, Level& to) {
        const auto& source = from.id ? entries_[from.id - 1].state : from.scratch;
        if (!source.allowed[byte]) return false;
        to.id = from.id ? entries_[from.id - 1].targets[byte] : 0;
        if (to.id) return true;
        if (!step(program, source, byte, to.scratch)) return false;
        if (from.id && entries_.size() < capacity) {
            std::size_t index = 0;
            while (index < entries_.size() && entries_[index].state != to.scratch) ++index;
            if (index == entries_.size()) entries_.push_back({std::move(to.scratch)});
            to.id = static_cast<std::uint8_t>(index + 1);
            entries_[from.id - 1].targets[byte] = to.id;
        }
        return true;
    }

private:
    static constexpr std::size_t capacity = 64;
    struct Entry {
        Frontier state;
        std::array<std::uint8_t, 256> targets{};
    };
    std::vector<Entry> entries_;
};

} // namespace gbnf::detail

namespace gbnf {

Vocabulary::Vocabulary(std::span<const std::string_view> tokens)
    : trie_(std::make_shared<detail::Trie>(tokens)) {}

Vocabulary::Vocabulary(std::span<const std::string> tokens)
    : trie_(std::make_shared<detail::Trie>(tokens)) {}

std::size_t Vocabulary::size() const noexcept { return trie_->next_token.size(); }

void compute_token_mask(const GrammarState& state, const Vocabulary& vocab,
                        std::span<std::uint64_t> out_bitmask) {
    if (out_bitmask.size() < vocab.mask_words()) {
        throw std::invalid_argument("token mask buffer is too small");
    }
    std::fill(out_bitmask.begin(), out_bitmask.end(), 0);
    const auto& trie = *vocab.trie_;
    const auto& program = *state.program_;
    auto mark = [&](detail::Index link) {
        while (link) {
            const auto id = link - 1;
            out_bitmask[id / 64] |= std::uint64_t{1} << (id % 64);
            link = trie.next_token[id];
        }
    };

    // Iterative DFS prunes a whole subtree at the first rejected byte.
    detail::Transitions transitions(*state.frontier_);
    std::deque<detail::Transitions::Level> levels(1);
    std::size_t depth = 0;
    levels[0].id = 1;
    levels[0].child = trie.nodes[0].child;
    mark(trie.nodes[0].token);
    for (;;) {
        auto& level = levels[depth];
        if (!level.child) {
            if (depth == 0) break;
            --depth;
            continue;
        }
        const auto& edge = trie.nodes[level.child];
        level.child = edge.sibling;
        if (levels.size() == depth + 1) levels.emplace_back();
        auto& next = levels[depth + 1];
        if (!transitions.advance(program, level, edge.byte, next)) continue;
        mark(edge.token);
        if (edge.child) {
            next.child = edge.child;
            ++depth;
        }
    }
}

} // namespace gbnf
