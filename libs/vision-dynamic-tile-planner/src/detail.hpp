#pragma once

#include "vision_tiles/types.hpp"

namespace vision_tiles::detail {

// Compare nonnegative fractions even when a cross product would exceed 64 bits.
// After equal integer parts, taking reciprocals reverses the comparison.
constexpr bool less(Fraction a, Fraction b) noexcept {
    for (;;) {
        const auto left = a.numerator / a.denominator;
        const auto right = b.numerator / b.denominator;
        if (left != right) {
            return left < right;
        }
        const auto x = a.numerator % a.denominator;
        const auto y = b.numerator % b.denominator;
        if (x == 0 || y == 0) {
            return x < y;
        }
        const auto previous_denominator = a.denominator;
        a = {b.denominator, y};
        b = {previous_denominator, x};
    }
}

Layout layout(std::uint32_t width, std::uint32_t height, std::uint32_t tile_size,
              std::uint32_t rows, std::uint32_t cols, Fit fit) noexcept;

} // namespace vision_tiles::detail
