// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace fused_swiglu {

inline constexpr int block_size = 256;

// Native little-endian records. The first word is an IEEE binary16 scale.
struct IQ2Group {
    std::uint8_t grid[4];
    std::uint16_t low;
    std::uint16_t high;
};

struct BlockIQ2XXS {
    std::uint16_t d;
    IQ2Group groups[8];
};

struct BlockIQ1S {
    std::uint16_t d;
    std::uint8_t qs[32];
    std::uint16_t qh[8];
};

static_assert(sizeof(IQ2Group) == 8 && offsetof(IQ2Group, low) == 4);
static_assert(sizeof(BlockIQ2XXS) == 66 && offsetof(BlockIQ2XXS, groups) == 2);
static_assert(sizeof(BlockIQ1S) == 50 && offsetof(BlockIQ1S, qh) == 34);

float from_half(std::uint16_t bits) noexcept;
std::uint16_t to_half(float value) noexcept;

// Scalar lookup requires 0 <= index < block_size.
float weight(const BlockIQ2XXS& block, int index) noexcept;
float weight(const BlockIQ1S& block, int index) noexcept;

using BlockOutput = std::span<float, block_size>;
using BlockInput = std::span<const float, block_size>;
void decode(const BlockIQ2XXS& block, BlockOutput output) noexcept;
void decode(const BlockIQ1S& block, BlockOutput output) noexcept;

// Offline encoders use a peak-based scale and search each group's codebook.
// They return false on non-finite input, leaving the destination unchanged.
bool encode(BlockInput input, BlockIQ2XXS& block) noexcept;
bool encode(BlockInput input, BlockIQ1S& block) noexcept;

} // namespace fused_swiglu
