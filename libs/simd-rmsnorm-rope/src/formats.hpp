// SPDX-License-Identifier: MIT
#pragma once
#include "simd_rmsnorm_rope.hpp"

#include <bit>
#include <limits>

namespace simd_rmsnorm_rope::detail {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

// IEEE binary16, round to nearest with ties to even. Preserve the sign and
// upper payload bits of NaNs and force the quiet bit.
inline std::uint16_t pack_half(float x) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto exp = (bits >> 23) & 255u;
    const auto frac = bits & 0x7fffffu;
    if (exp == 255) {
        const auto payload = frac == 0 ? 0u : 0x200u | (frac >> 13);
        return static_cast<std::uint16_t>(sign | 0x7c00u | payload);
    }
    if (exp > 142) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exp < 102) return static_cast<std::uint16_t>(sign);

    // Subnormals retain progressively fewer bits of the full significand.
    const auto shift = exp < 113 ? 126u - exp : 13u;
    const auto sig = exp < 113 ? frac | 0x800000u : frac;
    const auto bias = (1u << (shift - 1)) - 1u + ((sig >> shift) & 1u);
    const auto exponent = exp < 113 ? 0u : (exp - 112u) << 10;
    return static_cast<std::uint16_t>(sign | (exponent + ((sig + bias) >> shift)));
}

inline float unpack_half(std::uint16_t x) noexcept {
    const auto sign = static_cast<std::uint32_t>(x & 0x8000u) << 16;
    auto exp = (x >> 10) & 31u;
    auto frac = x & 1023u;
    if (exp == 0) {
        if (frac == 0) return std::bit_cast<float>(sign);
        const auto shift = static_cast<unsigned>(std::countl_zero(frac) - 21);
        exp = 113u - shift;
        frac = (frac << shift) & 1023u;
    } else if (exp == 31) {
        exp = 255;
        if (frac != 0) frac |= 0x200u;
    } else {
        exp += 112u;
    }
    return std::bit_cast<float>(sign | (exp << 23) | (frac << 13));
}

inline std::uint16_t pack_bfloat(float x) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
    return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline float unpack_bfloat(std::uint16_t x) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(x) << 16);
}

} // namespace simd_rmsnorm_rope::detail
