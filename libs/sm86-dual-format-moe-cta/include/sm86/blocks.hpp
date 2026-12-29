// SPDX-License-Identifier: MIT
#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace sm86 {
inline constexpr unsigned QK_K = 256;

// On-wire blocks. d is the raw binary16 scale. All multibyte fields are LE.
struct BlockIQ2XXS {
    std::uint16_t d;
    std::uint8_t qs[64]; // eight groups of four indices and a signs/scale word
};
struct BlockIQ1S {
    std::uint16_t d;
    std::uint8_t qs[32];
    std::uint16_t qh[8]; // upper three bits per index, scale and delta sign
};
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(BlockIQ2XXS) == 66 && offsetof(BlockIQ2XXS, qs) == 2);
static_assert(sizeof(BlockIQ1S) == 50 && offsetof(BlockIQ1S, qh) == 34);
static_assert(std::is_trivially_copyable_v<BlockIQ2XXS> && std::is_trivially_copyable_v<BlockIQ1S>);

float fp16_to_float(std::uint16_t bits) noexcept;
std::uint16_t float_to_fp16(float value) noexcept;

using BlockInput = std::span<const float, QK_K>;
using BlockOutput = std::span<float, QK_K>;
void dequantize(const BlockIQ2XXS& block, BlockOutput output) noexcept;
void dequantize(const BlockIQ1S& block, BlockOutput output) noexcept;

// False for non-finite input or an unrepresentable scale. Destination unchanged on error.
bool quantize(BlockInput input, BlockIQ2XXS& block) noexcept;
bool quantize(BlockInput input, BlockIQ1S& block) noexcept;
} // namespace sm86
