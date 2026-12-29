#pragma once

#include <qmse/search.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do {                                                       \
    if (!(expr)) {                                                             \
        std::fprintf(stderr, "%s(%d) failed check: %s\n", __FILE__, __LINE__, #expr); \
        std::abort();                                                          \
    }                                                                          \
} while (false)

namespace test {

inline constexpr std::array bits{2, 3, 4, 8};
inline constexpr std::array<std::size_t, 4> sizes{32, 64, 128, 256};
inline constexpr std::array modes{qmse::Mode::symmetric, qmse::Mode::asymmetric};
inline constexpr std::array methods{qmse::Method::golden_section, qmse::Method::brent};

constexpr bool identical(double a, double b) noexcept {
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

inline void compare(const qmse::Trial& a, const qmse::Trial& b) {
    CHECK(test::identical(a.ratio, b.ratio));
    CHECK(test::identical(a.mse, b.mse));
    CHECK(test::identical(a.cosine, b.cosine));
    CHECK(test::identical(a.objective, b.objective));
    CHECK(test::identical(a.quantizer.clip_lo, b.quantizer.clip_lo));
    CHECK(test::identical(a.quantizer.clip_hi, b.quantizer.clip_hi));
    CHECK(test::identical(a.quantizer.offset, b.quantizer.offset));
    CHECK(test::identical(a.quantizer.scale, b.quantizer.scale));
    CHECK(a.quantizer.code_min == b.quantizer.code_min);
    CHECK(a.quantizer.code_max == b.quantizer.code_max);
}

struct Generator {
    std::uint32_t state = 0x3df31063U;

    double uniform() {
        state = state * 0x398aa795U + 0x3c6fd2d1U;
        return (double(state) + 0.5) * 0x1p-32;
    }

    float laplace() {
        const double u = uniform() - 0.5;
        return static_cast<float>(std::copysign(-std::log(1.0 - 2.0 * std::abs(u)), u));
    }
};

} // namespace test
