// SPDX-License-Identifier: MIT
#pragma once

#include "avx_q4k_moe.hpp"

#include <bit>
#include <cstring>
#include <limits>

namespace avx_q4k_moe::detail {

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// Binary16 to binary32, including signed zeros and subnormals. No F16C needed.
static inline float from_half(std::uint16_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const std::uint32_t magnitude = bits & 0x7fffu;
    if (magnitude < 0x400) {
        const float value = static_cast<float>(magnitude) * 0x1p-24f;
        return sign ? -value : value;
    }
    const auto bias = magnitude >= 0x7c00 ? 224u : 112u;
    return std::bit_cast<float>(sign | ((magnitude << 13) + (bias << 23)));
}

static inline std::uint32_t load32(const std::uint8_t* bytes) noexcept {
    std::uint32_t word;
    std::memcpy(&word, bytes, sizeof(word));
    return word;
}

// Decode four fields at once. Bits 6 and 7 of bytes 0..7 extend the
// two sets of nibbles in bytes 8..11.
static inline ScalesMins decode(const BlockQ4K& block) noexcept {
    const auto a = load32(block.scales);
    const auto b = load32(block.scales + 4);
    const auto c = load32(block.scales + 8);
    const std::uint32_t words[4] = {
        a & 0x3f3f3f3fu, (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u),
        b & 0x3f3f3f3fu, ((c >> 4) & 0x0f0f0f0fu) | ((b >> 2) & 0x30303030u)
    };
    return std::bit_cast<ScalesMins>(words);
}

using Kernel = void (*)(MatrixView, std::size_t rows, std::size_t blocks,
                        std::size_t tokens, const BlockQ8K*, float*) noexcept;

void scalar(MatrixView, std::size_t, std::size_t, std::size_t, const BlockQ8K*, float*) noexcept;
void avx2(MatrixView, std::size_t, std::size_t, std::size_t, const BlockQ8K*, float*) noexcept;
void avx_vnni(MatrixView, std::size_t, std::size_t, std::size_t, const BlockQ8K*, float*) noexcept;
void quantize_scalar(const float*, std::size_t, BlockQ8K*) noexcept;
void quantize_avx2(const float*, std::size_t, BlockQ8K*) noexcept;

struct Kernels {
    Kernel matmul;
    void (*quantize)(const float*, std::size_t count, BlockQ8K*) noexcept;
};

Kernels resolve(Backend backend) noexcept;

} // namespace avx_q4k_moe::detail
