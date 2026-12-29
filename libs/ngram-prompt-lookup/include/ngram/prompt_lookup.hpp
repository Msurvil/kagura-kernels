// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>

namespace ngram {

using Token = std::int32_t;
inline constexpr std::size_t max_order = 64;
inline constexpr std::size_t no_parent = (std::numeric_limits<std::size_t>::max)();

struct Config {
    std::size_t min_ngram = 2;
    std::size_t max_ngram = 6;
    std::size_t draft_len = 8;
    bool prefer_recent = true;        // false selects the oldest occurrence
    std::size_t top_m = 0;            // enable propose_top() by reserving branch space
    std::size_t max_chain_probes = 0; // per length, including collisions; 0 is exhaustive
};

struct Draft {
    std::span<const Token> tokens{};
    std::size_t ngram = 0;  // zero indicates no match
    std::size_t source = 0; // offset of the first proposed token in history
};

enum class GroupBy { draft, next_token };

struct Candidate {
    std::span<const Token> tokens{};
    std::size_t source = 0;
    std::size_t frequency = 0;
    std::size_t leaf = no_parent; // final node, possibly a prefix of another draft
};

struct Node {
    Token token;
    std::size_t parent; // no_parent denotes the implicit root
};

struct DraftTree {
    std::size_t ngram = 0;
    std::span<const Candidate> candidates{}; // decreasing frequency, then preferred source
    std::span<const Node> nodes{};           // parents precede children
};

class PromptLookup {
public:
    // Throws std::invalid_argument for invalid orders or a zero draft length.
    explicit PromptLookup(Config config = {});
    ~PromptLookup();
    PromptLookup(PromptLookup&&) noexcept;
    PromptLookup& operator=(PromptLookup&&) noexcept;
    PromptLookup(const PromptLookup&) = delete;
    PromptLookup& operator=(const PromptLookup&) = delete;

    // Growing the capacity preserves history. All operations below are allocation-free.
    void reserve(std::size_t capacity);
    [[nodiscard]] std::size_t capacity() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::span<const Token> history() const noexcept;

    // On overflow or an invalid new length, return false and leave history unchanged.
    [[nodiscard]] bool append(Token token) noexcept;
    [[nodiscard]] bool append(std::span<const Token> tokens) noexcept;
    [[nodiscard]] bool rollback(std::size_t new_len) noexcept;
    [[nodiscard]] bool truncate(std::size_t new_len) noexcept { return rollback(new_len); }
    void clear() noexcept { (void)rollback(0); }

    // Returned views borrow storage until mutation. The next propose_top() also
    // replaces the previous tree. A disabled tree (top_m == 0) is empty.
    [[nodiscard]] Draft propose() const noexcept;
    [[nodiscard]] DraftTree propose_top(GroupBy group = GroupBy::draft) noexcept;

private:
    struct Storage;
    Config config_;
    std::unique_ptr<Storage> data_;
};

} // namespace ngram
