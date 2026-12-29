#pragma once

#include "moe_quant/quant.hpp"

namespace moe_quant::detail {

template<class T>
using Kernel = void (*)(const T*, std::size_t, Block32&) noexcept;

struct Kernels {
    Backend backend;
    Kernel<float> fp32;
    Kernel<BFloat16> bf16;
};

Kernels select_kernels(Backend requested);

void scalar_block(const float* input, std::size_t count, Block32& output) noexcept;
void scalar_block(const BFloat16* input, std::size_t count, Block32& output) noexcept;

#ifdef MOE_QUANT_HAS_AVX2
void avx2_block(const float* input, std::size_t count, Block32& output) noexcept;
void avx2_block(const BFloat16* input, std::size_t count, Block32& output) noexcept;
#endif

// Below this magnitude the FP32 reciprocal multiplier can overflow.
inline constexpr float tiny_peak = 0x1p-120f;

} // namespace moe_quant::detail
