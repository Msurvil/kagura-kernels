// SPDX-License-Identifier: MIT
#pragma once

#include "simd_q8/quant.h"

#include <limits>

namespace simd_q8::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// Internal block functions process whole blocks. Only activation takes elements.
template<class B>
struct BlockOps {
    void (*fp32)(const float*, B*, std::size_t) noexcept;
    void (*bf16)(const std::uint16_t*, B*, std::size_t) noexcept;
    void (*fused)(const float*, const float*, B*, std::size_t) noexcept;
    void (*decode)(const B*, float*, std::size_t) noexcept;
};

struct Kernels {
    BlockOps<BlockQ8_1> half;
    BlockOps<BlockQ8_1F32> full;
    void (*activation)(const float*, const float*, float*, std::size_t) noexcept;
};

extern const Kernels scalar, avx2, vnni;

inline constexpr float half_max = 65504.0f;
template<class B> inline constexpr bool half_header = std::is_same_v<B, BlockQ8_1>;

// Leave one ULP of headroom so rounding d up cannot overflow d * 127.
template<class B> inline constexpr float input_limit =
    half_header<B> ? 127.0f * half_max : 0x1.fffffcp127f;

// Blocks below this threshold need extra care with the scale or reciprocal.
template<class B> inline constexpr float small_peak =
    127.0f * (half_header<B> ? 0x1p-24f : std::numeric_limits<float>::min());

template<class B> void pack_scalar(const float* x, B& block) noexcept;

}  // namespace simd_q8::detail
