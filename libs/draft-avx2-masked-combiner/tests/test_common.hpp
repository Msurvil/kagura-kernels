#pragma once

#include "masked_combiner/combiner.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace test_support {

inline void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::abort();
    }
}

inline void require_close(float actual, float expected, float tolerance,
                          const char* message) {
    if (!(std::isfinite(actual) && std::isfinite(expected) &&
          std::fabs(actual - expected) <= tolerance) &&
        !(std::isnan(actual) && std::isnan(expected))) {
        std::fprintf(stderr, "FAIL: %s actual=%g expected=%g\n", message,
                     static_cast<double>(actual), static_cast<double>(expected));
        std::abort();
    }
}

inline std::uint32_t bits(float value) noexcept {
    return std::bit_cast<std::uint32_t>(value);
}

inline float pattern(std::size_t index, std::size_t salt) noexcept {
    const std::uint32_t x = static_cast<std::uint32_t>(index * 2654435761u + salt * 2246822519u);
    const std::int32_t signed_value = static_cast<std::int32_t>((x >> 8) & 0x00ffffffu) - 0x00800000;
    return static_cast<float>(signed_value) / 1048576.0f;
}

}  // namespace test_support
