#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace vnni {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<float>::digits == 24, "IEEE binary32 is required");

// BF16 expansion preserves every bit, including the signaling bit of a NaN.
[[nodiscard]] constexpr float decode_bf16(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(std::uint32_t{bits} << 16);
}

[[nodiscard]] constexpr std::uint16_t encode_bf16(float value) noexcept {
    const auto x = std::bit_cast<std::uint32_t>(value);
    if ((x & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((x >> 16) | 0x40u);
    }
    // At a midpoint only an odd retained significand should carry.
    return static_cast<std::uint16_t>((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

// Match F16C, including quieting of signaling NaNs in both directions.
[[nodiscard]] constexpr float decode_fp16(std::uint16_t bits) noexcept {
    const std::uint32_t sign = (bits & 0x8000u) << 16;
    const std::uint32_t exp = (bits >> 10) & 31u;
    const std::uint32_t frac = bits & 0x3ffu;
    if (exp == 0) {
        if (frac == 0) {
            return std::bit_cast<float>(sign);
        }
        // Subnormals have value frac * 2^-24. Move the leading 1 to bit 23.
        const auto leading = static_cast<std::uint32_t>(std::bit_width(frac) - 1);
        const auto mantissa = (frac << (23 - leading)) & 0x7fffffu;
        return std::bit_cast<float>(sign | ((103u + leading) << 23) | mantissa);
    }
    if (exp == 31) {
        const auto payload = frac == 0 ? 0u : (frac << 13) | 0x400000u;
        return std::bit_cast<float>(sign | 0x7f800000u | payload);
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (frac << 13));
}

[[nodiscard]] constexpr std::uint16_t encode_fp16(float value) noexcept {
    const auto x = std::bit_cast<std::uint32_t>(value);
    const auto sign = (x >> 16) & 0x8000u;
    const auto exp = (x >> 23) & 0xffu;
    const auto frac = x & 0x7fffffu;
    if (exp >= 143u) {
        const auto payload = exp == 255u && frac != 0 ? (frac >> 13) | 0x200u : 0u;
        return static_cast<std::uint16_t>(sign | 0x7c00u | payload);
    }
    if (exp < 102u) { // Strictly below half the smallest subnormal.
        return static_cast<std::uint16_t>(sign);
    }

    // Round the integer significand once. A carry can cross the normal or
    // infinity boundary, so add the rounded fraction to the biased exponent.
    const bool subnormal = exp < 113u;
    const auto shift = subnormal ? 126u - exp : 13u;
    const auto significand = subnormal ? 0x800000u | frac : frac;
    const auto exponent = subnormal ? 0u : (exp - 112u) << 10;
    const auto half = 1u << (shift - 1);
    const auto rounded = (significand + half - 1u + ((significand >> shift) & 1u)) >> shift;
    return static_cast<std::uint16_t>(sign | (exponent + rounded));
}

} // namespace vnni
