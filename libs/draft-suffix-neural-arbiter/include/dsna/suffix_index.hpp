#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace dsna {

using Token = std::uint32_t;
inline constexpr std::size_t max_draft = 32;
inline constexpr std::size_t min_match = 2;
inline constexpr std::size_t max_match = 16;
inline constexpr std::size_t window = 32768;
inline constexpr std::size_t max_candidates = 4;

struct TokenBlock {
    std::array<Token, max_draft> data{};
    std::size_t size{};

    [[nodiscard]] std::span<const Token> view() const noexcept {
        return {data.data(), std::min(size, max_draft)};
    }
};

struct Candidate {
    TokenBlock tokens{};
    std::size_t match_len{};
    std::size_t recency_dist{};
    std::size_t freq_count{};
};

struct Matches {
    std::array<Candidate, max_candidates> entries{};
    std::size_t size{};

    [[nodiscard]] std::span<const Candidate> view() const noexcept {
        return {entries.data(), std::min(size, max_candidates)};
    }
};

// A single writer owns each context. Results own their continuation tokens.
class SuffixIndex {
public:
    SuffixIndex();
    ~SuffixIndex();
    SuffixIndex(const SuffixIndex&) = delete;
    SuffixIndex& operator=(const SuffixIndex&) = delete;

    void clear() noexcept;
    void push(Token token) noexcept;
    void append(std::span<const Token> tokens) noexcept;
    [[nodiscard]] std::size_t size() const noexcept;

    // Longest match first, then newest occurrence. One entry per distance.
    [[nodiscard]] Matches lookup(std::size_t limit = max_draft) const noexcept;

private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
};

} // namespace dsna
