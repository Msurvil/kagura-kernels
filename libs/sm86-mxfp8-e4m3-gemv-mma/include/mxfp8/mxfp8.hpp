// SPDX-License-Identifier: MIT
#pragma once

#include "mxfp8/block.hpp"

#include <bit>
#include <limits>
#include <span>

namespace mxfp8 {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

constexpr float decode_e4m3(std::uint8_t code) noexcept {
    const unsigned mag = code & 0x7fu;
    const unsigned sign = (code & 0x80u) << 24;
    if (mag == 127) return std::bit_cast<float>(sign | 0x7fc00000u);
    if (mag < 8) {
        const float sub = static_cast<float>(mag) * 0x1p-9f;
        return sign ? -sub : sub;
    }
    return std::bit_cast<float>(sign | ((mag + 120u * 8u) << 20));
}

// Round to nearest, ties to even. Finite overflow and infinities saturate.
constexpr std::uint8_t encode_e4m3(float x) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const unsigned sign = (bits >> 24) & 0x80u;
    const unsigned mag = bits & 0x7fffffffu;
    unsigned code;
    if (mag > 0x7f800000u) {
        code = 127;
    } else if (mag >= 0x43e00000u) {  // 448
        code = 126;
    } else if (mag < 0x3c800000u) {   // 2^-6
        const float units = std::bit_cast<float>(mag) * 512.0f;
        code = static_cast<unsigned>(units);
        const float tail = units - static_cast<float>(code);
        if (tail > 0.5f || (tail == 0.5f && (code & 1u))) ++code;
    } else {
        code = ((mag + 0x7ffffu + ((mag >> 20) & 1u)) >> 20) - 120u * 8u;
    }
    return static_cast<std::uint8_t>(sign | code);
}

constexpr float decode_e8m0(std::uint8_t scale) noexcept {
    if (scale == 255) return std::bit_cast<float>(0x7fc00000u);
    if (!scale) return 0x1p-127f;
    return std::bit_cast<float>(static_cast<std::uint32_t>(scale) << 23);
}

constexpr float dequantize_value(std::uint8_t code, std::uint8_t scale) noexcept {
    if (scale == 255 || (code & 127u) == 127u)
        return std::bit_cast<float>(((code & 128u) << 24) | 0x7fc00000u);
    // Multiplication by a power of two is exact, even for the smallest
    // possible nonzero product (2^-136). Normal products have biased
    // exponent scale + exponent - 7, which must not exceed 254.
    const int exponent = (code & 127) >> 3;
    if (static_cast<int>(scale) + exponent > 261)
        return (code & 128) ? -std::numeric_limits<float>::infinity()
                            : std::numeric_limits<float>::infinity();
    return decode_e4m3(code) * decode_e8m0(scale);
}

constexpr BFloat16 to_bf16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const unsigned sign = (bits >> 16) & 0x8000u;
    const unsigned mag = bits & 0x7fffffffu;
    const unsigned rounded = (mag + 0x7fffu + ((mag >> 16) & 1u)) >> 16;
    return static_cast<BFloat16>(sign | (mag > 0x7f800000u ? 0x7fc0u : rounded));
}

constexpr float from_bf16(BFloat16 bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

BlockMXFP8 quantize(std::span<const float, block_size> input) noexcept;
void dequantize(const BlockMXFP8& block, std::span<float, block_size> out) noexcept;
void dequantize_bf16(const BlockMXFP8& block, std::span<BFloat16, block_size> out) noexcept;

// Y[M,N] = X[M,K] * W[N,K]^T. W contains N rows of K/32 blocks.
// All buffers are contiguous and non-overlapping. Invalid arguments return false.
bool reference_gemm(const float* x, const BlockMXFP8* weights, float* y,
                    int m, int n, int k) noexcept;
// Same operation with BF16 inputs and weights rounded to BF16 before accumulation.
bool reference_gemm(const BFloat16* x, const BlockMXFP8* weights, float* y,
                    int m, int n, int k) noexcept;

}  // namespace mxfp8
