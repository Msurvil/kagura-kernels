#pragma once

#include <mxfp8/mxfp8.hpp>

#include <bit>
#include <cstdio>
#include <cstdlib>

namespace test {
using Values = std::array<float, mxfp8::block_size>;

[[noreturn]] inline void fail(const char* file, int line, const char* expr) {
    std::fprintf(stderr, "%s(%d) failed: %s\n", file, line, expr);
    std::exit(EXIT_FAILURE);
}

constexpr std::uint32_t bits(float x) noexcept {
    return std::bit_cast<std::uint32_t>(x);
}

inline void compare(mxfp8::InputBlock a, mxfp8::InputBlock b) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (test::bits(a[i]) != test::bits(b[i])) {
            std::fprintf(stderr, "Lane %zu: %08x vs %08x\n", i,
                         static_cast<unsigned>(test::bits(a[i])),
                         static_cast<unsigned>(test::bits(b[i])));
            std::exit(EXIT_FAILURE);
        }
    }
}
} // namespace test

// Keep checks active in Release builds.
#define CHECK(expr) do { if (!(expr)) test::fail(__FILE__, __LINE__, #expr); } while (false)
