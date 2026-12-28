// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "iq1s_moe/grid_codes.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace iq1s_moe {

inline constexpr std::size_t kBlockWeights = 256;
inline constexpr std::size_t kGroupWeights = 8;
inline constexpr std::size_t kGroupsPerBlock = kBlockWeights / kGroupWeights;
inline constexpr std::size_t kGridEntries = 2048;
inline constexpr float kIq1sDelta = 0.125F;

// GGUF IQ1_S uses a two-byte IEEE-754 binary16 super-scale, one low-byte grid
// index for each 8-weight group, and one 16-bit word per 32-weight sub-block.
// qh bits 0..11 hold four 3-bit index extensions, bits 12..14 hold an odd
// scale multiplier selector, and bit 15 selects the +/- delta offset.
struct alignas(std::uint16_t) IQ1SBlock {
    std::uint16_t d;
    std::uint8_t qs[kBlockWeights / 8];
    std::uint16_t qh[kBlockWeights / 32];
};
static_assert(sizeof(IQ1SBlock) == 50, "IQ1_S blocks must occupy exactly 50 bytes");
static_assert(alignof(IQ1SBlock) == alignof(std::uint16_t), "IQ1_S block alignment changed");
static_assert(offsetof(IQ1SBlock, d) == 0, "IQ1_S scale offset changed");
static_assert(offsetof(IQ1SBlock, qs) == 2, "IQ1_S low-index offset changed");
static_assert(offsetof(IQ1SBlock, qh) == 34, "IQ1_S high-index offset changed");

using GridVector = std::array<std::int8_t, kGroupWeights>;
using StandardGrid = std::array<GridVector, kGridEntries>;

consteval StandardGrid make_standard_grid() {
    StandardGrid result{};
    for (std::size_t index = 0; index < kGridEntries; ++index) {
        const std::uint16_t code = kStandardGridCodes[index];
        for (std::size_t element = 0; element < kGroupWeights; ++element) {
            const std::int8_t ternary = static_cast<std::int8_t>((code >> (2U * element)) & 3U);
            result[index][element] = static_cast<std::int8_t>(ternary - 1);
        }
    }
    return result;
}

inline constexpr StandardGrid kStandardGrid = make_standard_grid();

[[nodiscard]] constexpr const StandardGrid & standard_grid() noexcept { return kStandardGrid; }

[[nodiscard]] float fp16_to_fp32(std::uint16_t bits) noexcept;
[[nodiscard]] std::uint16_t fp32_to_fp16(float value) noexcept;
[[nodiscard]] constexpr float bf16_to_fp32(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}
[[nodiscard]] std::uint16_t fp32_to_bf16(float value) noexcept;

[[nodiscard]] constexpr std::uint16_t grid_index(const IQ1SBlock &block,
                                                  std::size_t group) noexcept {
    const std::size_t sub_block = group / 4;
    const std::size_t within = group % 4;
    return static_cast<std::uint16_t>(block.qs[group] |
                                      (((block.qh[sub_block] >> (3U * within)) & 7U) << 8U));
}

[[nodiscard]] constexpr float block_group_scale(const IQ1SBlock &block,
                                                std::size_t sub_block) noexcept {
    const std::uint16_t word = block.qh[sub_block];
    const std::uint16_t selector = static_cast<std::uint16_t>((word >> 12U) & 7U);
    return static_cast<float>(2U * selector + 1U);
}

[[nodiscard]] constexpr float block_group_delta(const IQ1SBlock &block,
                                                std::size_t sub_block) noexcept {
    return (block.qh[sub_block] & 0x8000U) != 0U ? -kIq1sDelta : kIq1sDelta;
}

void dequantize_iq1s_block(const IQ1SBlock &block,
                           std::span<float, kBlockWeights> output) noexcept;
void dequantize_iq1s(std::span<const IQ1SBlock> blocks,
                    std::span<float> output) noexcept;

// Deterministic synthetic quantization for fixtures and benchmarks. The input
// and output lengths must be a multiple of 256. No global mutable state is used.
void quantize_iq1s(std::span<const float> input,
                   std::span<IQ1SBlock> output) noexcept;
[[nodiscard]] std::vector<IQ1SBlock> quantize_iq1s(std::span<const float> input);

} // namespace iq1s_moe
