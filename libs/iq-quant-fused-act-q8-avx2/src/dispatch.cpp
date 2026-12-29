// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace iq_quant {
namespace {

bool supports_avx2_fma() noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // GCC and Clang include OS support for XMM/YMM state in these CPU flags.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

const detail::Kernels& select(Backend requested) noexcept {
    if (requested != Backend::Scalar && best_backend() == Backend::AVX2_FMA) {
        return detail::avx2;
    }
    return detail::scalar;
}

} // namespace

Backend best_backend() noexcept {
    static const Backend detected = supports_avx2_fma() ? Backend::AVX2_FMA : Backend::Scalar;
    return detected;
}

void fused_swiglu_q8(const float* gate, const float* up, BlockQ8K* out,
                     std::size_t blocks, Backend backend) noexcept {
    select(backend).fused(gate, up, out, blocks);
}

void fused_swiglu_q8_inplace(float* gate, const float* up, std::size_t blocks,
                             Backend backend) noexcept {
    static_assert(sizeof(BlockQ8K) % sizeof(float) == 0);
    constexpr auto stride = sizeof(BlockQ8K) / sizeof(float);
    static_assert(stride < kBlockSize);
    const auto fused = select(backend).fused;
    for (std::size_t b = 0; b < blocks; ++b) {
        BlockQ8K packed;
        fused(gate + b * kBlockSize, up + b * kBlockSize, &packed, 1);
        // Only overwrite already-consumed floats. Avoid type-punning float storage.
        std::memcpy(gate + b * stride, &packed, sizeof(packed));
    }
}

void swiglu_f32(const float* gate, const float* up, float* activations,
                std::size_t blocks, Backend backend) noexcept {
    select(backend).swiglu(gate, up, activations, blocks);
}

void quantize_q8k(const float* activations, BlockQ8K* out, std::size_t blocks,
                  Backend backend) noexcept {
    select(backend).quantize(activations, out, blocks);
}

} // namespace iq_quant
