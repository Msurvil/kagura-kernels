#pragma once

#include <dsna/arbiter.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace test {

inline void check(bool ok, const char* expr, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) failed %s\n", file, line, expr);
        std::abort();
    }
}

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

inline bool close(double a, double b) {
    return std::abs(a - b) < 1e-10;
}

inline bool equal(std::span<const dsna::Token> tokens, std::initializer_list<dsna::Token> values) {
    return std::equal(tokens.begin(), tokens.end(), values.begin(), values.end());
}

inline dsna::Candidate candidate(std::size_t n, std::size_t length, dsna::Token first = 10) {
    dsna::Candidate result{};
    result.match_len = n;
    result.recency_dist = 64;
    result.freq_count = 1;
    result.tokens.size = length;
    for (std::size_t i = 0; i < std::min(length, dsna::max_draft); ++i) {
        result.tokens.data[i] = first + static_cast<dsna::Token>(i);
    }
    return result;
}

struct Draft final : dsna::DraftSource {
    std::size_t calls{};
    std::size_t requested{};
    std::size_t limit = dsna::max_draft;
    dsna::Token first = 80;
    dsna::TokenBlock prefix{};

    std::size_t generate(std::span<const dsna::Token> input,
                         std::span<dsna::Token> output) noexcept override {
        ++calls;
        requested = output.size();
        prefix.size = input.size();
        std::copy(input.begin(), input.end(), prefix.data.begin());
        const auto length = std::min(output.size(), limit);
        for (std::size_t i = 0; i < length; ++i) {
            output[i] = first + static_cast<dsna::Token>(i);
        }
        return length;
    }
};

} // namespace test
