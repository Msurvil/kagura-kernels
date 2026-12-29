// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace mla {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// Native-endian storage bits. Narrowing rounds to nearest, ties to even.
// Preserve the sign and high payload bits of NaNs, setting the quiet bit.
constexpr std::uint16_t float_to_bf16(float x) noexcept {
    const auto u = std::bit_cast<std::uint32_t>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x40u);
    }
    return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

constexpr float bf16_to_float(std::uint16_t x) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(x) << 16);
}

constexpr std::uint16_t float_to_fp16(float x) noexcept {
    const auto u = std::bit_cast<std::uint32_t>(x);
    const auto sign = (u >> 16) & 0x8000u;
    const auto mag = u & 0x7fffffffu;
    if (mag >= 0x7f800000u) {
        const auto payload = mag == 0x7f800000u ? 0u : ((mag >> 13) & 0x3ffu) | 0x200u;
        return static_cast<std::uint16_t>(sign | 0x7c00u | payload);
    }
    if (mag >= 0x47800000u) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (mag < 0x33000000u) return static_cast<std::uint16_t>(sign);

    // A subnormal retains the implicit leading one, shifted by the exponent deficit.
    const bool subnormal = mag < 0x38800000u;
    const unsigned shift = subnormal ? 126u - (mag >> 23) : 13u;
    const auto sig = subnormal ? (mag & 0x7fffffu) | 0x800000u : mag - 0x38000000u;
    const auto bias = (1u << (shift - 1u)) - 1u + ((sig >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | ((sig + bias) >> shift));
}

constexpr float fp16_to_float(std::uint16_t x) noexcept {
    const auto sign = static_cast<std::uint32_t>(x & 0x8000u) << 16;
    const auto exponent = (x >> 10) & 31u;
    const auto mantissa = static_cast<std::uint32_t>(x & 0x3ffu);
    if (exponent == 0) {
        const float value = static_cast<float>(mantissa) * 0x1p-24f;
        return sign ? -value : value;
    }
    const auto biased = exponent == 31u ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (biased << 23) | (mantissa << 13));
}

} // namespace mla
