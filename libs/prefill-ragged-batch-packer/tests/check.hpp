#pragma once

#include "ragged/pack.hpp"

#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <span>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s:%d failed: %s\n", file, line, expression);
    std::abort();
}

inline std::span<const ragged::backend> engines() {
    using ragged::backend;
    static constexpr std::array modes{backend::scalar, backend::automatic, backend::avx2};
    return std::span<const backend>(modes).first(ragged::avx2_available() ? 3 : 2);
}

inline std::uint32_t bits(float x) {
    return std::bit_cast<std::uint32_t>(x);
}

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
