// SPDX-License-Identifier: MIT
#pragma once

#include "kv_int4.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace kv_int4::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
inline constexpr float half_max = 65504.0f;

// All encoder inputs have already been limited to the finite binary16 range.
// Round to nearest, breaking ties toward the even significand.
inline std::uint16_t encode_half(float x) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto mag = bits & 0x7fffffffu;
    if (mag >= 0x38800000u) {  // Normal, exponent >= -14.
        const auto rounded = mag + 0xfffu + ((mag >> 13) & 1u);
        return static_cast<std::uint16_t>(sign | ((rounded - 0x38000000u) >> 13));
    }
    if (mag <= 0x33000000u) {  // At most half of the smallest subnormal.
        return static_cast<std::uint16_t>(sign);
    }
    const auto shift = 126u - (mag >> 23);
    const auto sig = (mag & 0x7fffffu) | 0x800000u;
    const auto bias = (1u << (shift - 1u)) - 1u + ((sig >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | ((sig + bias) >> shift));
}

inline float decode_half(std::uint16_t h) noexcept {
    const auto mag = static_cast<std::uint32_t>(h & 0x7fffu);
    if (mag < 0x400u) {
        const float val = static_cast<float>(mag) * 0x1p-24f;
        return (h & 0x8000u) ? -val : val;
    }
    const auto sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const auto bias = mag < 0x7c00u ? 0x38000000u : 0x70000000u;
    return std::bit_cast<float>(sign | ((mag << 13) + bias));
}

template<class Block>
inline constexpr bool asymmetric = std::is_same_v<Block, BlockKVQ4Asym>;

struct Quantizer {
    float offset;
    float inverse;
};

// Use the stored coefficients for encoding as well as decoding.
template<class Block>
inline Quantizer init_block(Block& block, float lo, float hi) noexcept {
    float offset = 0.0f;
    float step;
    if constexpr (asymmetric<Block>) {
        block.zero_min = encode_half(lo == 0.0f ? 0.0f : lo);
        offset = decode_half(block.zero_min);
        step = (hi - lo) / 15.0f;
    } else {
        step = std::max(hi / 7.0f, -lo / 8.0f);
    }
    block.scale = step > 0.0f ? std::max<std::uint16_t>(1, encode_half(step)) : 0;
    return {offset, block.scale ? 1.0f / decode_half(block.scale) : 0.0f};
}

template<class Block>
struct Kernels {
    void (*pack)(const float*, Block*, std::size_t) noexcept;
    void (*unpack)(const Block*, float*, std::size_t) noexcept;
    float (*dot)(const float*, const Block*, std::size_t) noexcept;
    void (*accum)(float*, float, const Block*, std::size_t) noexcept;
};

struct BackendKernels {
    Kernels<BlockKVQ4Asym> asym;
    Kernels<BlockKVQ4Sym> sym;
};

extern const BackendKernels scalar;
#ifdef KV_INT4_HAS_AVX2
extern const BackendKernels avx2;
#endif

}  // namespace kv_int4::detail
