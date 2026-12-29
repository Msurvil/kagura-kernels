#pragma once

#include "prefill/lse_merge.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace test {

inline constexpr std::array<std::size_t, 5> dimensions{64, 128, 192, 256, 512};
inline constexpr std::array orders{prefill::Reduction::sequential, prefill::Reduction::pairwise};
inline constexpr std::array backends{prefill::Backend::scalar, prefill::Backend::avx2_fma};

inline std::span<const prefill::Backend> available_backends() {
    return std::span{backends}.first(prefill::avx2_fma_available() ? 2 : 1);
}

[[noreturn]] inline void fail(const char* condition, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, condition);
    std::abort();
}

inline bool near(double a, double b, double tolerance = 1e-12) {
    return std::abs(a - b) <= tolerance;
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) ::test::fail(#expr, __FILE__, __LINE__); } while (false)
