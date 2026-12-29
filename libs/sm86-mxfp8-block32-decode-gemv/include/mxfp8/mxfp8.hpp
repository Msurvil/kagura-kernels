#pragma once

#include "shape.hpp"

#include <bit>
#include <cstdint>
#include <span>

namespace mxfp8 {

using Byte = std::uint8_t;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// Keep signed zeros. Both reserved codes decode to quiet NaNs.
[[nodiscard]] constexpr float decode_e4m3fn(Byte code) noexcept {
    const unsigned magnitude = code & 0x7fu;
    const unsigned exponent = magnitude >> 3;
    const unsigned fraction = magnitude & 7u;
    const unsigned sign = (code & 0x80u) << 24;
    if (exponent == 0) {
        const float value = static_cast<float>(fraction) * 0x1p-9f;
        return sign ? -value : value;
    }
    const unsigned bits = magnitude == 127 ? 0x7fc00000u
                                          : ((exponent + 120) << 23) | (fraction << 20);
    return std::bit_cast<float>(sign | bits);
}

// Round to nearest, ties to even, with finite saturation.
[[nodiscard]] constexpr Byte encode_e4m3fn(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto magnitude = bits & 0x7fffffffu;
    const auto sign = (bits >> 24) & 0x80u;
    if (magnitude > 0x7f800000u) {
        return static_cast<Byte>(sign | 0x7fu);
    }
    if (magnitude >= std::bit_cast<std::uint32_t>(448.0f)) {
        return static_cast<Byte>(sign | 0x7eu);
    }
    if (magnitude <= std::bit_cast<std::uint32_t>(0x1p-10f)) {
        return static_cast<Byte>(sign);
    }
    // Count the hidden bit as part of the rounded significand, including
    // carries across the subnormal/normal boundary and exponent boundaries.
    const unsigned exponent = magnitude >> 23;
    const unsigned significand = (magnitude & 0x7fffffu) | 0x800000u;
    const unsigned shift = exponent < 121 ? 141 - exponent : 20;
    const unsigned base = exponent < 121 ? 0 : (exponent - 121) << 3;
    const unsigned bias = (1u << (shift - 1)) - 1 + ((significand >> shift) & 1u);
    return static_cast<Byte>(sign | (base + ((significand + bias) >> shift)));
}

[[nodiscard]] constexpr float decode_e8m0(Byte code) noexcept {
    if (code == 0) return 0x1p-127f;
    if (code == 255) return std::bit_cast<float>(0x7fc00000u);
    return std::bit_cast<float>(static_cast<std::uint32_t>(code) << 23);
}

// Round down to a power of two. Clamp zero and positive underflow to 2^-127.
[[nodiscard]] constexpr Byte encode_e8m0(float scale) noexcept {
    if (!(scale >= 0.0f) || scale == std::numeric_limits<float>::infinity()) return 255;
    return static_cast<Byte>((std::bit_cast<std::uint32_t>(scale) >> 23) & 0xffu);
}

// Caller-owned, non-overlapping planes. All sizes must match exactly.
// Invalid shapes and extents throw std::invalid_argument.
void quantize(std::span<const float> weights, std::span<Byte> e4m3, std::span<Byte> e8m0);
void dequantize(std::span<const Byte> e4m3, std::span<const Byte> e8m0,
                std::span<float> weights);

// Row-major W[N,K], X[M,K], Y[M,N]. Residual may alias Y exactly.
void gemv_reference(Shape shape, std::span<const Byte> e4m3, std::span<const Byte> e8m0,
                    std::span<const float> x, std::span<float> y,
                    std::span<const float> residual = {});

} // namespace mxfp8
