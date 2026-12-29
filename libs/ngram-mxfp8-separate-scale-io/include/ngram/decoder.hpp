#pragma once

#include "ngram/layout.hpp"

#include <bit>
#include <limits>
#include <span>

namespace ngram {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// E4M3 uses the top finite exponent, reserving just magnitude 0x7f for NaN.
// Construct the binary32 result directly so scale zero and subnormal products
// work even when the host flushes floating-point subnormals to zero.
constexpr float decode_value(Byte code, Byte scale) noexcept {
    const auto magnitude = code & 0x7fu;
    if (magnitude == 0x7f || scale == 0xff) {
        return std::bit_cast<float>(std::uint32_t{0x7fc00000});
    }
    const std::uint32_t sign = std::uint32_t{code & 0x80u} << 24;
    if (!magnitude) {
        return std::bit_cast<float>(sign);
    }

    const int field = static_cast<int>(magnitude >> 3);
    const std::uint32_t significand = (magnitude & 7u) + (field ? 8u : 0u);
    const int top = static_cast<int>(std::bit_width(significand)) - 1;
    const std::uint32_t normalized = significand << (23 - top);
    // The E8M0 bias cancels the FP32 bias. E4M3 contributes bias 7 and
    // three fraction bits. Subnormal E4M3 values use exponent field 1.
    const int exponent = scale + (field ? field : 1) - 10 + top;
    if (exponent >= 255) {
        return std::bit_cast<float>(sign | 0x7f800000u);
    }
    if (exponent <= 0) {
        return std::bit_cast<float>(sign | (normalized >> (1 - exponent)));
    }
    return std::bit_cast<float>(sign | (static_cast<std::uint32_t>(exponent) << 23)
                                | (normalized & 0x7fffffu));
}

void decode_row(std::span<const Byte> codes, std::span<const Byte> scales,
                std::span<float> output);

} // namespace ngram
