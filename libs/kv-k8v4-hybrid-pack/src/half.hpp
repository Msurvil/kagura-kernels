// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace k8v4::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// Binary16 metadata uses round-to-nearest, ties-to-even, with finite saturation.
inline std::uint16_t to_half(float x) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto mag = bits & 0x7fffffffu;
    if (mag >= 0x477fe000u) return static_cast<std::uint16_t>(sign | 0x7bffu);
    if (mag >= 0x38800000u) {
        const auto rounded = mag + 0xfffu + ((mag >> 13) & 1u);
        return static_cast<std::uint16_t>(sign | ((rounded - 0x38000000u) >> 13));
    }
    if (mag < 0x33000000u) return static_cast<std::uint16_t>(sign);
    // Subnormals have a fixed unit of 2^-24 and no implicit leading bit.
    const auto shift = 126u - (mag >> 23);
    const auto mantissa = (mag & 0x7fffffu) | 0x800000u;
    const auto bias = (1u << (shift - 1)) - 1u + ((mantissa >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | ((mantissa + bias) >> shift));
}

inline float from_half(std::uint16_t h) noexcept {
    const auto sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const auto mag = static_cast<std::uint32_t>(h & 0x7fffu);
    if (mag < 0x400u) {
        const float sub = static_cast<float>(mag) * 0x1p-24f;
        return sign ? -sub : sub;
    }
    const auto bias = mag < 0x7c00u ? 0x38000000u : 0x70000000u;
    return std::bit_cast<float>(sign | ((mag << 13) + bias));
}

inline std::uint16_t encode_scale(float scale) noexcept {
    // Subnormal steps are coarse. Round them up to avoid clipping the peak.
    if (scale >= 0x1p-14f) return to_half(scale);
    if (!(scale > 0.0f)) return 0;
    const auto sub = to_half(scale);
    return static_cast<std::uint16_t>(sub + (from_half(sub) < scale));
}

inline std::uint16_t value_scale(float lo, float hi) noexcept {
    // Opposite finite FP32 extremes can overflow a float subtraction.
    return encode_scale(static_cast<float>((static_cast<double>(hi) - lo) / 15.0));
}

inline float inverse_scale(std::uint16_t scale) noexcept {
    return scale == 0 ? 0.0f : 1.0f / from_half(scale);
}

}  // namespace k8v4::detail
