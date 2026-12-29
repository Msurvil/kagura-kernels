// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gbnf {

namespace detail {
struct Program;
struct Frontier;
struct Trie;
} // namespace detail

class GrammarError : public std::runtime_error {
public:
    GrammarError(std::size_t line, std::size_t column, const std::string& message);
    [[nodiscard]] std::size_t line() const noexcept { return line_; }
    [[nodiscard]] std::size_t column() const noexcept { return column_; }

private:
    std::size_t line_, column_;
};

struct CompileOptions {
    // Maximum number of pending rule returns. Tail calls do not consume a slot.
    std::size_t max_stack_depth = 256;
};

class GrammarState;
class Vocabulary;

class Grammar {
public:
    [[nodiscard]] static Grammar compile(std::string_view source, CompileOptions options = {});
    [[nodiscard]] GrammarState start() const;

private:
    explicit Grammar(std::shared_ptr<const detail::Program> program);
    std::shared_ptr<const detail::Program> program_;
};

class GrammarState {
public:
    // A snapshot is itself a branchable state. Copies share immutable storage.
    using Snapshot = GrammarState;
    [[nodiscard]] Snapshot snapshot() const noexcept { return *this; }
    void restore(const Snapshot& saved) noexcept { *this = saved; }

    // A rejected byte or token leaves the state unchanged.
    [[nodiscard]] bool advance_byte(std::uint8_t byte);
    [[nodiscard]] bool advance_token(std::string_view bytes);
    [[nodiscard]] bool can_finish() const noexcept;
    [[nodiscard]] std::size_t stack_count() const noexcept;

private:
    friend class Grammar;
    friend void compute_token_mask(const GrammarState&, const Vocabulary&,
                                   std::span<std::uint64_t>);
    GrammarState(std::shared_ptr<const detail::Program> program,
                 std::shared_ptr<const detail::Frontier> frontier);
    std::shared_ptr<const detail::Program> program_;
    std::shared_ptr<const detail::Frontier> frontier_;
};

// Construction copies token bytes into a trie. Input indices are token IDs.
class Vocabulary {
public:
    explicit Vocabulary(std::span<const std::string_view> tokens);
    explicit Vocabulary(std::span<const std::string> tokens);
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::size_t mask_words() const noexcept { return (size() + 63) / 64; }

private:
    friend void compute_token_mask(const GrammarState&, const Vocabulary&,
                                   std::span<std::uint64_t>);
    std::shared_ptr<const detail::Trie> trie_;
};

// Set bit i % 64 of word i / 64 iff the full token is a viable prefix.
// Requires at least vocab.mask_words() words. Unused bits and words are cleared.
void compute_token_mask(const GrammarState& state, const Vocabulary& vocab,
                        std::span<std::uint64_t> out_bitmask);

} // namespace gbnf
