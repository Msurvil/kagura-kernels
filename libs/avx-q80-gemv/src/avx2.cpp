// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace q80::detail {
namespace {

// Round |v| to nearest with ties away from zero, then restore the sign.
// Testing the fraction avoids rounding a value just below 0.5 up to 1.
__m256i round_codes(__m256 v, __m256 inv) noexcept {
    const __m256 scaled = _mm256_mul_ps(v, inv);
    const __m256 mag = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), scaled);
    const __m256i base = _mm256_cvttps_epi32(mag);
    const __m256 frac = _mm256_sub_ps(mag, _mm256_cvtepi32_ps(base));
    const __m256 carry = _mm256_cmp_ps(frac, _mm256_set1_ps(0.5f), _CMP_GE_OQ);
    return _mm256_sign_epi32(_mm256_sub_epi32(base, _mm256_castps_si256(carry)),
                             _mm256_castps_si256(scaled));
}

float peak_value(const __m256 (&v)[4]) noexcept {
    // Absolute binary32 bit patterns are ordered as unsigned integers.
    // This also propagates every NaN to the range check.
    const auto mask = _mm256_set1_epi32(0x7fffffff);
    auto peak = _mm256_setzero_si256();
    for (auto f : v)
        peak = _mm256_max_epu32(peak, _mm256_and_si256(mask, _mm256_castps_si256(f)));
    auto p = _mm_max_epu32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
    p = _mm_max_epu32(p, _mm_srli_si128(p, 8));
    p = _mm_max_epu32(p, _mm_srli_si128(p, 4));
    return _mm_cvtss_f32(_mm_castsi128_ps(p));
}

}  // namespace

bool quantize_avx2(const float* src, std::size_t blocks, BlockQ8_0* dst) noexcept {
    for (std::size_t k = 0; k < blocks; ++k, src += QK8_0) {
        const __m256 v[4]{_mm256_loadu_ps(src), _mm256_loadu_ps(src + 8),
                          _mm256_loadu_ps(src + 16), _mm256_loadu_ps(src + 24)};
        const float peak = peak_value(v);
        if (!(peak <= max_input)) return false;
        const auto inv = _mm256_set1_ps(set_scale(dst[k], peak));
        const auto lo = _mm256_packs_epi32(round_codes(v[0], inv), round_codes(v[1], inv));
        const auto hi = _mm256_packs_epi32(round_codes(v[2], inv), round_codes(v[3], inv));
        // PACK operates separately in each 128-bit lane.
        const auto bytes = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(lo, hi), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[k].qs), bytes);
    }
    return true;
}

constinit const Kernels avx2{quantize_avx2, integer_dot, dot, gemm};

}  // namespace q80::detail
