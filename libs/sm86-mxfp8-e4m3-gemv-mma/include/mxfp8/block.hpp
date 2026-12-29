// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mxfp8 {

inline constexpr int block_size = 32;

// Storage order along K. No padding, including between consecutive blocks.
struct BlockMXFP8 {
    std::uint8_t values[block_size];
    std::uint8_t scale;
};

static_assert(sizeof(BlockMXFP8) == 33 && alignof(BlockMXFP8) == 1);
static_assert(offsetof(BlockMXFP8, scale) == 32);
static_assert(std::is_trivially_copyable_v<BlockMXFP8>);

// Raw IEEE bfloat16 bits, also used by the CUDA interface.
using BFloat16 = std::uint16_t;

}  // namespace mxfp8
