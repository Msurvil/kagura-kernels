// SPDX-License-Identifier: MIT
#include "unicode.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>

namespace structured_json_dfa {

// The sorted token IDs give a preorder traversal. Each edge stores the
// index immediately beyond its descendants, including all terminal IDs.
struct TokenMasker::Trie {
    struct Edge {
        std::uint32_t end, first_id, last_id;
        std::uint16_t depth;
        std::uint8_t byte;
        bool plain_only;
    };
    std::vector<Edge> edges;
    std::vector<std::uint32_t> ids;
    std::vector<std::uint64_t> plain_mask;
    std::size_t longest_plain = 0;

    template<class String>
    explicit Trie(std::span<const String> tokens) {
        if (tokens.size() >= detail::none) throw std::invalid_argument("too many tokens");
        for (const auto& token : tokens)
            if (token.size() > max_token_bytes) throw std::invalid_argument("token too long");
        ids.resize(tokens.size());
        plain_mask.resize(ids.size() / 64 + (ids.size() % 64 != 0));
        std::iota(ids.begin(), ids.end(), 0u);
        std::sort(ids.begin(), ids.end(), [&](auto a, auto b) { return tokens[a] < tokens[b]; });

        std::array<std::uint32_t, max_token_bytes + 1> path{};
        edges.push_back({0, 0, 0, 0, 0, true}); // the empty token
        std::string_view previous;
        for (std::uint32_t i = 0; i < ids.size(); ++i) {
            const std::string_view word = tokens[ids[i]];
            std::size_t shared = 0;
            while (shared < previous.size() && shared < word.size() &&
                   previous[shared] == word[shared]) ++shared;
            for (auto d = previous.size(); d > shared; --d)
                edges[path[d]].end = static_cast<std::uint32_t>(edges.size());
            for (auto j = shared; j < word.size(); ++j) {
                if (edges.size() >= detail::none) throw std::invalid_argument("token trie too large");
                path[j + 1] = static_cast<std::uint32_t>(edges.size());
                edges.push_back({0, i, i, static_cast<std::uint16_t>(j + 1),
                                 static_cast<std::uint8_t>(word[j]), true});
            }
            edges[path[word.size()]].last_id = i + 1;
            const bool plain = std::all_of(word.begin(), word.end(), [](char c) {
                const auto b = static_cast<std::uint8_t>(c);
                return b >= 0x20 && b <= 0x7f && c != '"' && c != '\\';
            });
            if (plain) {
                plain_mask[ids[i] / 64] |= std::uint64_t{1} << (ids[i] % 64);
                longest_plain = std::max(longest_plain, word.size());
            } else {
                for (std::size_t d = 0; d <= word.size(); ++d)
                    edges[path[d]].plain_only = false;
            }
            previous = word;
        }
        for (std::size_t d = 0; d <= previous.size(); ++d)
            edges[path[d]].end = static_cast<std::uint32_t>(edges.size());
    }
};

TokenMasker::TokenMasker(std::span<const std::string_view> tokens)
    : trie_(std::make_unique<Trie>(tokens)) {}
TokenMasker::TokenMasker(std::span<const std::string> tokens)
    : trie_(std::make_unique<Trie>(tokens)) {}
TokenMasker::TokenMasker(TokenMasker&&) noexcept = default;
TokenMasker& TokenMasker::operator=(TokenMasker&&) noexcept = default;
TokenMasker::~TokenMasker() = default;

std::size_t TokenMasker::word_count() const noexcept {
    return trie_->plain_mask.size();
}

bool TokenMasker::fill_mask(const ConstraintState& state, std::span<std::uint64_t> out) const noexcept {
    const auto words = word_count();
    if (out.size() < words) return false;
    // In a plain, non-enum string with room for every safe ASCII token,
    // apply those bits in bulk. Mixed subtrees still follow normal transitions.
    const bool bulk = state.phase_ == detail::Phase::text &&
                      state.decoder_.encoding == detail::Encoding::plain &&
                      state.match_ == detail::none &&
                      state.program_->nodes[state.node_].max_length - state.length_ >= trie_->longest_plain;
    if (bulk) std::copy(trie_->plain_mask.begin(), trie_->plain_mask.end(), out.begin());
    else std::fill_n(out.begin(), words, std::uint64_t{0});

    // Only visited depths are initialized. Scratch is local to this call,
    // allowing concurrent readers to share a vocabulary and compiled schema.
    ConstraintState path[max_token_bytes + 1];
    path[0] = state;
    const auto& edges = trie_->edges;
    for (std::size_t i = 0; i < edges.size();) {
        const auto& edge = edges[i];
        if (bulk && edge.plain_only) {
            i = edge.end;
            continue;
        }
        const auto d = edge.depth;
        if (d != 0) {
            path[d] = path[d - 1];
            if (!detail::Machine::step(path[d], edge.byte)) {
                i = edge.end;
                continue;
            }
        }
        for (auto j = edge.first_id; j < edge.last_id; ++j) {
            const auto id = trie_->ids[j];
            out[id / 64] |= std::uint64_t{1} << (id % 64);
        }
        ++i;
    }
    return true;
}

} // namespace structured_json_dfa
