#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace spec_suffix {

using Token = std::uint32_t;

struct SuffixMatch {
    std::size_t match_len{};
    std::size_t frequency{};
    std::span<const Token> tokens{};
};

class SuffixAutomaton {
public:
    static constexpr std::size_t max_capacity = std::size_t{1} << 28;

    explicit SuffixAutomaton(std::size_t capacity);
    ~SuffixAutomaton();

    SuffixAutomaton(const SuffixAutomaton&) = delete;
    SuffixAutomaton& operator=(const SuffixAutomaton&) = delete;

    // The first token beyond capacity starts a new context.
    void extend(Token token) noexcept;
    void reset() noexcept;

    // Only occurrences with a known follower qualify. The earliest one supplies
    // the continuation. Both returned views are valid until the next mutation.
    [[nodiscard]] SuffixMatch query(std::span<const Token> context,
                                    std::size_t max_tokens) const noexcept;
    [[nodiscard]] std::span<const Token> history() const noexcept;

    [[nodiscard]] std::size_t capacity() const noexcept;
    [[nodiscard]] std::size_t state_count() const noexcept;
    [[nodiscard]] std::size_t storage_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace spec_suffix
