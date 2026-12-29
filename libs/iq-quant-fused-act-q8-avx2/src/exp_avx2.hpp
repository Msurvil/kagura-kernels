// SPDX-License-Identifier: MIT
#pragma once

#include <immintrin.h>

namespace iq_quant::detail {

// exp(x) for x <= 0. At and below -104 the nearest FP32 result is zero.
inline __m256 exp_negative(__m256 x) noexcept {
    x = _mm256_max_ps(x, _mm256_set1_ps(-104.0f));
    // The FP32 spacing at this bias is 1. Rounding the FMA gives the nearest
    // integer n in [-150,0], with n+191 in the low bits of the biased value.
    const __m256 bias = _mm256_set1_ps(0x1.8p23f + (127 + 64));
    const __m256 biased = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504089f), bias);
    const __m256 n = _mm256_sub_ps(biased, bias);
    // r = x - n * ln(2), with the rounding residual of ln(2) kept separately.
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.69314718246459961f), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(1.90465429996e-9f), r);

    // Reduce the seventh-order Taylor series to degree six by subtracting
    // h^7 T7(r/h)/(64 * 7!) on [-h,h], h = ln(2)/2. The adjusted linear
    // coefficient still rounds to 1. Fold 2^-64 into the polynomial so
    // 2^(n+64) is normal even for n = -150.
    constexpr float h = 0.34657359028f;
    constexpr float c = 0x1p-64f;
    constexpr float c5 = c * (1.0f / 120 + h * h / 2880);
    constexpr float c3 = c * (1.0f / 6 - h * h * h * h / 5760);
    __m256 p = _mm256_set1_ps(c / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c / 2.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    const __m256i bits = _mm256_slli_epi32(_mm256_castps_si256(biased), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(bits));
}

} // namespace iq_quant::detail
