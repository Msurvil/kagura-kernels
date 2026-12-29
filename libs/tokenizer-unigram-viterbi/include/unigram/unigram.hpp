// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace unigram {

using TokenId = std::uint32_t;

struct Piece {
    std::string text;
    float score;
};

struct Match {
    TokenId id;
    float score;
    std::size_t length;  // Consumed bytes, including one for a byte fallback.
};

class PieceTrie {
public:
    // IDs are vocabulary indices. Missing <0xHH> entries are appended in byte order.
    explicit PieceTrie(std::vector<Piece> vocabulary = {}, float byte_score = -20.0F);

    [[nodiscard]] std::size_t size() const noexcept { return pieces_.size(); }
    [[nodiscard]] std::size_t max_piece_length() const noexcept { return max_length_; }
    [[nodiscard]] const Piece& piece(TokenId id) const { return pieces_.at(id); }
    [[nodiscard]] TokenId byte_id(unsigned char byte) const noexcept { return bytes_[byte]; }
    [[nodiscard]] std::string decode(std::span<const TokenId> ids) const;

    // Visit increasing lengths. Supply a fallback when no ordinary one-byte piece exists.
    template<class Visitor>
    void for_each_match(std::string_view input, std::size_t offset, Visitor&& visit) const {
        if (offset >= input.size()) {
            return;
        }
        const auto first = static_cast<unsigned char>(input[offset]);
        auto node = roots_[first];
        const TokenId terminal = nodes_[node].terminal;
        const TokenId single = terminal == missing ? bytes_[first] : terminal;
        visit(Match{single, pieces_[single].score, 1});
        for (auto pos = offset + 1; node != 0 && pos < input.size(); ++pos) {
            node = child(nodes_[node], static_cast<unsigned char>(input[pos]));
            const TokenId id = nodes_[node].terminal;
            if (id != missing) {
                visit(Match{id, pieces_[id].score, pos - offset + 1});
            }
        }
    }

private:
    static constexpr TokenId missing = (std::numeric_limits<TokenId>::max)();
    struct Node {
        TokenId terminal = missing;
        std::uint32_t first_child = 0;
        std::uint16_t count = 0;
    };

    [[nodiscard]] std::uint32_t child(const Node& parent, unsigned char label) const noexcept;

    std::vector<Piece> pieces_;
    std::array<TokenId, 256> bytes_{};
    std::array<std::uint32_t, 256> roots_{};
    std::vector<Node> nodes_;             // Index zero is the root and missing edge sentinel.
    std::vector<unsigned char> labels_;   // Siblings occupy a sorted, contiguous range.
    std::size_t max_length_ = 1;
};

class ViterbiScratch {
public:
    explicit ViterbiScratch(std::size_t max_bytes = 0);
    void reserve(std::size_t max_bytes);
    [[nodiscard]] std::size_t capacity() const noexcept { return tokens_.size(); }

private:
    struct Cell {
        double score;
        TokenId id;
        std::uint32_t length;
    };
    std::vector<Cell> cells_;
    std::vector<TokenId> tokens_;

    friend std::span<const TokenId> encode_viterbi(const PieceTrie&, std::string_view,
                                                   ViterbiScratch&);
};

// No allocations. Throws length_error if input exceeds capacity. The view borrows scratch.
[[nodiscard]] std::span<const TokenId> encode_viterbi(const PieceTrie& trie,
                                                      std::string_view input,
                                                      ViterbiScratch& scratch);

struct Segmentation {
    std::vector<TokenId> ids;
    double score;
};

// Descending log score. Ties prefer longer last pieces, recursively.
[[nodiscard]] std::vector<Segmentation> encode_nbest(const PieceTrie& trie,
                                                      std::string_view input,
                                                      std::size_t n);

// Draw with weight exp(alpha * path_score). nbest == 0 uses the complete lattice.
[[nodiscard]] std::vector<TokenId> encode_sample(const PieceTrie& trie, std::string_view input,
                                                 std::mt19937_64& rng, double alpha = 1.0,
                                                 std::size_t nbest = 0);

}  // namespace unigram
