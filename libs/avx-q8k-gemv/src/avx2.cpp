// SPDX-License-Identifier: MIT
#include "simd.h"

namespace q8k::detail {
namespace {

float absmax(const float* src) noexcept {
    // Positive IEEE-754 bit patterns sort in magnitude order, including Inf/NaN.
    const __m256i mask = _mm256_set1_epi32(0x7fffffff);
    __m256i a = _mm256_setzero_si256(), b = a;
    for (int i = 0; i < 256; i += 16) {
        a = _mm256_max_epi32(a, _mm256_and_si256(mask, _mm256_castps_si256(_mm256_loadu_ps(src + i))));
        b = _mm256_max_epi32(b, _mm256_and_si256(mask, _mm256_castps_si256(_mm256_loadu_ps(src + i + 8))));
    }
    const __m256i peaks = _mm256_max_epi32(a, b);
    __m128i v = _mm_max_epi32(_mm256_castsi256_si128(peaks), _mm256_extracti128_si256(peaks, 1));
    v = _mm_max_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_max_epi32(v, _mm_srli_si128(v, 4));
    return _mm_cvtss_f32(_mm_castsi128_ps(v));
}

__m256i quantize32(const float* src, __m256 inverse, std::int8_t* dst) noexcept {
    const auto convert = [inverse](const float* p) {
        return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), inverse));
    };
    const __m256i lo = _mm256_packs_epi32(convert(src), convert(src + 8));
    const __m256i hi = _mm256_packs_epi32(convert(src + 16), convert(src + 24));
    // Undo the lane-local order of the two packs before forming sub-block sums.
    const __m256i q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi),
                                                 _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), q);
    return _mm256_maddubs_epi16(_mm256_set1_epi8(1), q);
}

} // namespace

void quantize_avx2(const float* src, BlockQ8K* dst, std::size_t blocks) noexcept {
    for (std::size_t k = 0; k < blocks; ++k, src += QK_K) {
        BlockQ8K& b = dst[k];
        const float peak = absmax(src);
        if (peak == 0) {
            b = {};
            continue;
        }
        if (!(peak >= std::numeric_limits<float>::min() * 127.f &&
              peak <= std::numeric_limits<float>::max() / 2)) {
            scalar.quantize(src, &b, 1);
            continue;
        }
        b.d = peak / 127.f;
        const __m256 inverse = _mm256_set1_ps(1.f / b.d);
        const auto pairs = [&](int i) {
            return quantize32(src + i, inverse, b.qs + i);
        };
        const auto sum64 = [&](int i) {
            return _mm256_hadd_epi16(pairs(i), pairs(i + 32));
        };
        const __m256i a = _mm256_hadd_epi16(sum64(0), sum64(64));
        const __m256i c = _mm256_hadd_epi16(sum64(128), sum64(192));
        const __m256i sums = _mm256_hadd_epi16(a, c);
        const __m128i even = _mm256_castsi256_si128(sums);
        const __m128i odd = _mm256_extracti128_si256(sums, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(b.bsums), _mm_unpacklo_epi16(even, odd));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(b.bsums + 8), _mm_unpackhi_epi16(even, odd));
    }
}

constinit const Kernels avx2{quantize_avx2, integer, dot, gemm};
} // namespace q8k::detail
