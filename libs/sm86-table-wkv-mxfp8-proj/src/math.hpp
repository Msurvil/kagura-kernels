// SPDX-License-Identifier: MIT
#pragma once

#include <wkv/projection.hpp>

#include <bit>
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define WKV_INLINE __host__ __device__ __forceinline__
#else
#define WKV_INLINE inline
#endif

namespace wkv::detail {

WKV_INLINE float from_bits(std::uint32_t bits) noexcept {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

WKV_INLINE float madd(float x, float y, float z) noexcept {
#ifdef __CUDA_ARCH__
    return __fmaf_rn(x, y, z);
#else
    return std::fma(x, y, z);
#endif
}

// exp(-|x|), using the same range reduction on both targets. The degree-8
// Taylor polynomial is evaluated only on [-ln(2)/2, ln(2)/2]. Split the
// scaling factor for gradual underflow. Guard NaNs before converting to int.
WKV_INLINE float sigmoid(float x) noexcept {
    if (x != x) return from_bits(0x7fc00000u);
    const float a = x < 0.0f ? -x : x;
    if (a >= 104.0f) return x < 0.0f ? 0.0f : 1.0f;
    const int n = static_cast<int>(madd(a, 0x1.715476p+0f, 0.5f));
    const float k = static_cast<float>(n);
    const float r = madd(k, 0x1.7f7d1cp-20f, madd(k, 0x1.62e4p-1f, -a));
    float p = 1.0f / 40320.0f;
    p = madd(r, p, 1.0f / 5040.0f);
    p = madd(r, p, 1.0f / 720.0f);
    p = madd(r, p, 1.0f / 120.0f);
    p = madd(r, p, 1.0f / 24.0f);
    p = madd(r, p, 1.0f / 6.0f);
    p = madd(r, p, 0.5f);
    p = madd(r, p, 1.0f);
    p = madd(r, p, 1.0f);
    const int shift = n > 126 ? 64 : 0;
    const float factor = from_bits(static_cast<std::uint32_t>(127 - n + shift) << 23);
    const float e = (p * factor) * (shift ? 0x1p-64f : 1.0f);
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

WKV_INLINE float inverse_rms(float sum, float epsilon) noexcept {
    const float mean = sum / static_cast<float>(hidden_size) + epsilon;
#ifdef __CUDA_ARCH__
    return __fdiv_rn(1.0f, __fsqrt_rn(mean));
#else
    return 1.0f / std::sqrt(mean);
#endif
}

WKV_INLINE float blend(float projected, float inv, float gate, float residual) noexcept {
    const float normalized = projected * inv;
    const float g = sigmoid(gate);
    const float result = madd(g, normalized, (1.0f - g) * residual);
    return result == result ? result : from_bits(0x7fc00000u);
}

}  // namespace wkv::detail
#undef WKV_INLINE
