// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace bpe {

using TokenId = std::int32_t;

// IDs are zero-based positions in the supplied vocabulary. The constructor
// copies the bytes, so these views only need to survive model construction.
struct Token {
    std::string_view bytes;
    bool special = false;
};

struct Merge {
    TokenId left;
    TokenId right;
    TokenId result;
    std::uint32_t rank;
};

class Scratch {
public:
    // One symbol and at most one live heap entry per input byte.
    void reserve(std::size_t input_bytes);

private:
    friend class Tokenizer;
    using Index = std::uint32_t;
    static constexpr Index none = (std::numeric_limits<Index>::max)();

    struct Symbol {
        TokenId id;
        Index prev, next, heap_pos;
    };
    struct Edge {
        std::uint32_t rank;
        Index left;
        TokenId result;
        bool operator<(const Edge& other) const noexcept {
            return rank < other.rank || (rank == other.rank && left < other.left);
        }
    };

    std::vector<Symbol> symbols_;
    std::vector<Edge> heap_;

    void place(Index pos, Edge edge) noexcept;
    void sift_down(Index pos, Edge edge) noexcept;
    void repair(Index pos, Edge edge) noexcept;
    void erase(Index left) noexcept;
    void set(Edge edge);
};

class Tokenizer {
public:
    explicit Tokenizer(std::span<const Token> vocab, std::span<const Merge> merges = {});

    [[nodiscard]] std::size_t vocab_size() const noexcept { return flags_.size(); }
    [[nodiscard]] std::string_view bytes(TokenId id) const;
    [[nodiscard]] bool is_special(TokenId id) const;
    // Exact ordinary piece lookup. Returns -1 if absent.
    [[nodiscard]] TokenId piece_id(std::string_view piece) const noexcept;

    // Both operations replace out. Reserve input.size() IDs and scratch slots
    // before encoding to avoid any allocation, including the first call.
    void encode(std::string_view input, std::vector<TokenId>& out, Scratch& scratch) const;
    void decode_bytes(std::span<const TokenId> ids, std::string& out,
                      bool skip_special = false) const;

private:
    using Index = std::uint32_t;
    static constexpr Index ordinary_root = 1, special_root = 2;
    static constexpr std::uint8_t special = 1, has_merges = 2;

    // The two arrays are interleaved, with terminals stored alongside them.
    struct Cell {
        Index base = 0, check = 0;
        TokenId terminal = -1;
    };
    struct Rule {
        std::uint64_t key = 0;
        std::uint32_t rank = 0;
        TokenId result = -1;
    };

    std::string blob_;
    std::vector<Index> offsets_;
    std::vector<std::uint8_t> flags_;
    std::vector<Cell> trie_;
    std::array<bool, 256> special_starts_{};
    std::vector<Rule> rules_;

    void build_trie(std::span<const Token> vocab);
    void build_rules(std::span<const Merge> merges);
    [[nodiscard]] Index step(Index node, unsigned char byte) const noexcept;
    [[nodiscard]] TokenId longest_special(std::string_view input) const noexcept;
    [[nodiscard]] std::size_t rule_slot(std::uint64_t key) const noexcept;
    [[nodiscard]] const Rule* find_rule(TokenId left, TokenId right) const noexcept;
};

// The tokenizer must outlive this decoder. A sink receives complete UTF-8
// chunks whose views are only valid during the call. String overloads append.
class StreamDecoder {
public:
    explicit StreamDecoder(const Tokenizer& tokenizer, bool skip_special = false) noexcept
        : tokenizer_(tokenizer), skip_special_(skip_special) {}
    StreamDecoder(Tokenizer&&, bool = false) = delete;

    template <class Sink> requires std::invocable<Sink&, std::string_view>
    void push(TokenId id, Sink&& emit) {
        if (skip_special_ && tokenizer_.is_special(id)) {
            return;
        }
        auto input = tokenizer_.bytes(id);
        while (!input.empty()) {
            auto chunk = next_chunk(input);
            if (!chunk.empty()) {
                emit(chunk);
            }
        }
    }

    template <class Sink> requires std::invocable<Sink&, std::string_view>
    void flush(Sink&& emit) {
        if (used_ != 0) {
            reset();
            emit(replacement);
        }
    }

    void push(TokenId id, std::string& out) {
        push(id, [&out](std::string_view chunk) { out.append(chunk); });
    }
    void flush(std::string& out) {
        flush([&out](std::string_view chunk) { out.append(chunk); });
    }
    void reset() noexcept { used_ = 0; }

private:
    static constexpr std::string_view replacement = "\xef\xbf\xbd";
    const Tokenizer& tokenizer_;
    bool skip_special_;
    std::array<char, 4> pending_{};
    std::size_t used_ = 0;

    std::string_view next_chunk(std::string_view& input) noexcept;
};

} // namespace bpe
