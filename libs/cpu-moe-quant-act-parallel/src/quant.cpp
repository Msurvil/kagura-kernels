#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(MOE_QUANT_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace moe_quant {

bool avx2_fma_available() noexcept {
#if !defined(MOE_QUANT_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int cpu[4]{};
    __cpuid(cpu, 0);
    if (cpu[0] < 7) return false;
    __cpuidex(cpu, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((cpu[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(cpu, 7, 0);
    return (cpu[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

namespace detail {

Kernels select_kernels(Backend requested) {
#ifdef MOE_QUANT_HAS_AVX2
    if ((requested == Backend::automatic || requested == Backend::avx2_fma)
        && avx2_fma_available()) {
        return {Backend::avx2_fma, avx2_block, avx2_block};
    }
#endif
    if (requested == Backend::avx2_fma) {
        throw std::runtime_error("AVX2/FMA is unavailable");
    }
    if (requested != Backend::automatic && requested != Backend::scalar) {
        throw std::invalid_argument("unknown quantization backend");
    }
    return {Backend::scalar, scalar_block, scalar_block};
}

static float expand(float x) noexcept { return x; }
static float expand(BFloat16 x) noexcept { return x.to_float(); }

template<class T>
static void reference(const T* input, std::size_t count, Block32& output) noexcept {
    float values[block_size]{};
    float peak = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const float x = expand(input[i]);
        values[i] = std::isfinite(x) ? x : 0.0f;
        peak = std::max(peak, std::abs(values[i]));
    }

    // For the tiniest blocks keep a representable scale and avoid FP32 overflow.
    constexpr float min_peak = 127.0f * std::numeric_limits<float>::denorm_min();
    const float range = peak == 0 ? 0 : std::max(peak, min_peak);
    output.scale_f32 = range / 127.0f;
    double multiplier = 0;
    if (range >= tiny_peak) {
        multiplier = 127.0f / range;
    } else if (range > 0) {
        multiplier = 127.0 / range;
    }

    // Binary64 holds the exact product of two binary32 values. Round only once.
    output.sum_i32 = 0;
    for (std::size_t i = 0; i < block_size; ++i) {
        const auto q = static_cast<int>(std::nearbyint(values[i] * multiplier));
        output.q[i] = static_cast<std::int8_t>(q);
        output.uint8_offset[i] = static_cast<std::uint8_t>(q + 128);
        output.sum_i32 += q;
    }
}

void scalar_block(const float* input, std::size_t count, Block32& output) noexcept {
    reference(input, count, output);
}

void scalar_block(const BFloat16* input, std::size_t count, Block32& output) noexcept {
    reference(input, count, output);
}

} // namespace detail

Block32 quantize_block(std::span<const float> input, Backend backend) {
    if (input.size() > block_size) throw std::invalid_argument("block exceeds 32 lanes");
    Block32 output;
    detail::select_kernels(backend).fp32(input.data(), input.size(), output);
    return output;
}

Block32 quantize_block(std::span<const BFloat16> input, Backend backend) {
    if (input.size() > block_size) throw std::invalid_argument("block exceeds 32 lanes");
    Block32 output;
    detail::select_kernels(backend).bf16(input.data(), input.size(), output);
    return output;
}

} // namespace moe_quant
