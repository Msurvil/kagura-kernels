// SPDX-License-Identifier: MIT
#pragma once

#include <mhc/fused.hpp>
#include <cmath>

namespace mhc::detail {

inline constexpr int threads = 256;

template<class T>
bool valid(Config c, Pre<T> io) {
    return c.valid() && io.x && io.weight && io.normalized && io.h_res;
}

template<class T>
bool valid(Config c, Post<T> io) {
    return c.valid() && io.x && io.branch_out && io.y && io.h_res;
}

#if defined(__CUDACC__) || defined(__CUDA__)
#define MHC_INLINE __host__ __device__ __forceinline__
#else
#define MHC_INLINE inline
#endif

// exp(x) for x <= 0. Library expf implementations can differ by an ulp
// across platforms, enough to cross a BF16 rounding boundary after mixing.
// Reduce to |r| <= ln(2)/2 with a split ln(2), evaluate the Taylor series
// through degree eight (truncation < 3e-10), then scale by an exact power.
MHC_INLINE float shifted_exp(float x) {
    if (x != x) return x;
    if (x <= -104.f) return 0.f;
    const int k = static_cast<int>(x * 1.44269504089f - 0.5f);
    const float r = (x - k * 0.693115234375f) - k * 0.0000319461849453f;
    float p = 1.f / 40320;
    p = 1.f / 5040 + r * p;
    p = 1.f / 720 + r * p;
    p = 1.f / 120 + r * p;
    p = 1.f / 24 + r * p;
    p = 1.f / 6 + r * p;
    p = 0.5f + r * p;
    p = 1.f + r * p;
    p = 1.f + r * p;
#if defined(__CUDA_ARCH__)
    return ldexpf(p, k);
#else
    return std::ldexp(p, k);
#endif
}

// Keep the same reduction tree on CPU and GPU, including the split path.
template<class R>
MHC_INLINE R dot(const R* a, R x0, R x1, R x2, R x3) {
    return (a[0] * x0 + a[1] * x1) + (a[2] * x2 + a[3] * x3);
}

#undef MHC_INLINE

}  // namespace mhc::detail
