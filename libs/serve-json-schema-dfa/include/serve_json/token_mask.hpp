#pragma once

#include "dfa.hpp"

#include <span>
#include <string>
#include <vector>

namespace serve_json {

// Use one engine per concurrent decoder. Dfa copies share immutable tables.
class TokenMaskEngine {
    Dfa dfa_;
    std::unique_ptr<detail::MaskData> data_;
public:
    TokenMaskEngine(Dfa dfa, std::vector<std::string> vocabulary,
                    std::size_t cache_entries = 256);
    ~TokenMaskEngine();
    TokenMaskEngine(TokenMaskEngine&&) noexcept;
    TokenMaskEngine& operator=(TokenMaskEngine&&) noexcept;

    [[nodiscard]] State start() const noexcept { return dfa_.start(); }
    [[nodiscard]] bool accepting(const State& s) const noexcept { return dfa_.accepting(s); }
    [[nodiscard]] std::size_t vocab_size() const noexcept;
    [[nodiscard]] std::size_t mask_words() const noexcept;

    // Bit (id % 64) of word (id / 64). Invalid arguments throw invalid_argument.
    void compute_mask(const State& state, std::span<std::uint64_t> out);
    [[nodiscard]] bool advance_token(State& state, std::size_t id) const noexcept;
};

} // namespace serve_json
