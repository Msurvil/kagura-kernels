// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace avx_q4k_moe::detail {
namespace {

struct DotAVX2 {
    __m256i low_scale, high_scale;
    DotAVX2(short a, short b) noexcept
        : low_scale(_mm256_set1_epi16(a)), high_scale(_mm256_set1_epi16(b)) {}

    __m256i operator()(__m256i acc, __m256i lo, __m256i hi, __m256i x, __m256i y) const noexcept {
        // Adjacent pairs are bounded by 2*15*128, below int16 saturation.
        const auto a = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x), low_scale);
        const auto b = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, y), high_scale);
        return _mm256_add_epi32(acc, _mm256_add_epi32(a, b));
    }
};

// Locate the first signed absolute maximum, including ties with opposite
// signs. Positive finite IEEE float bit patterns compare in magnitude order.
float signed_peak(const float* x) noexcept {
    const auto abs_mask = _mm256_set1_epi32(0x7fffffff);
    auto magnitude = [&](int j) {
        return _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x + j)), abs_mask);
    };
    auto peaks = _mm256_setzero_si256();
    for (int j = 0; j < 256; j += 8) peaks = _mm256_max_epi32(peaks, magnitude(j));
    auto p = _mm_max_epi32(_mm256_castsi256_si128(peaks), _mm256_extracti128_si256(peaks, 1));
    p = _mm_max_epi32(p, _mm_shuffle_epi32(p, _MM_SHUFFLE(1, 0, 3, 2)));
    p = _mm_max_epi32(p, _mm_shuffle_epi32(p, _MM_SHUFFLE(2, 3, 0, 1)));
    peaks = _mm256_broadcastd_epi32(p);
    for (int j = 0; j < 256; j += 8) {
        const auto matches = _mm256_cmpeq_epi32(magnitude(j), peaks);
        const auto mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(matches)));
        if (mask) return x[j + std::countr_zero(mask)];
    }
    return 0;
}

void encode(const float* x, BlockQ8K& out) noexcept {
    const float peak = signed_peak(x);
    // Keep the zero, tiny and non-finite cases identical to the public encoder.
    const auto abs_bits = std::bit_cast<unsigned>(peak) & 0x7fffffffu;
    if (abs_bits <= std::bit_cast<unsigned>(0x1p-119f) || abs_bits >= 0x7f800000u) {
        quantize_q8k(std::span<const float, QK_K>(x, QK_K), out);
        return;
    }
    out.d = peak * (-1.0f / 128.0f);
    const auto factor = _mm256_set1_ps(-128.0f / peak);
    auto convert = [&](int j) {
        return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j), factor));
    };
    __m256i sums[8];
    for (int j = 0; j < 256; j += 32) {
        const auto a = _mm256_packs_epi32(convert(j), convert(j + 8));
        const auto b = _mm256_packs_epi32(convert(j + 16), convert(j + 24));
        // Undo the lane-local ordering of the two saturating packs.
        const auto q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b),
                                                   _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.qs + j), q);
        sums[j / 32] = _mm256_maddubs_epi16(_mm256_set1_epi8(1), q);
    }
    // Each lane reduces one group of 16. Interleave even and odd groups.
    for (int n = 8; n >= 2; n /= 2) {
        for (int j = 0; j < n; j += 2) sums[j / 2] = _mm256_hadd_epi16(sums[j], sums[j + 1]);
    }
    const auto even = _mm256_castsi256_si128(sums[0]), odd = _mm256_extracti128_si256(sums[0], 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.bsums), _mm_unpacklo_epi16(even, odd));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.bsums + 8), _mm_unpackhi_epi16(even, odd));
}

} // namespace

void avx2(MatrixView weights, std::size_t rows, std::size_t blocks, std::size_t m,
          const BlockQ8K* input, float* output) noexcept {
    run_batch<DotAVX2>(weights, rows, blocks, m, input, output);
}

void quantize_avx2(const float* input, std::size_t count, BlockQ8K* dest) noexcept {
    for (std::size_t k = 0; k < count; ++k) encode(input + k * QK_K, dest[k]);
}

} // namespace avx_q4k_moe::detail
