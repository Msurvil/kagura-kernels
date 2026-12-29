// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace qgemv::detail {

void quantize_avx2(const float* src, BlockQ8_1* dst, std::size_t blocks) noexcept {
    const auto abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (std::size_t b = 0; b < blocks; ++b, src += QK) {
        const auto v0 = _mm256_loadu_ps(src);
        const auto v1 = _mm256_loadu_ps(src + 8);
        const auto v2 = _mm256_loadu_ps(src + 16);
        const auto v3 = _mm256_loadu_ps(src + 24);
        const auto lo = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        const auto hi = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        const auto peaks = _mm256_max_ps(lo, hi);
        auto peak4 = _mm_max_ps(_mm256_castps256_ps128(peaks), _mm256_extractf128_ps(peaks, 1));
        peak4 = _mm_max_ps(peak4, _mm_movehl_ps(peak4, peak4));
        const float peak = _mm_cvtss_f32(_mm_max_ss(peak4, _mm_movehdup_ps(peak4)));
        if (peak < 128.0f * std::numeric_limits<float>::min()) {
            if (peak == 0) dst[b] = {};
            else quantize_scalar(src, dst + b, 1);
            continue;
        }
        const auto inv = _mm256_set1_ps(127.0f / peak);
        const auto q0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv));
        const auto q1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv));
        const auto q2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv));
        const auto q3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv));
        const auto p01 = _mm256_packs_epi32(q0, q1);
        const auto p23 = _mm256_packs_epi32(q2, q3);
        // The two pack operations interleave groups of four within 128-bit lanes.
        const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        const auto qs = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), order);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst[b].qs), qs);
        const auto sums = _mm256_madd_epi16(_mm256_add_epi16(p01, p23), _mm256_set1_epi16(1));
        auto total = fold_halves(sums);
        total = _mm_add_epi32(total, _mm_srli_si128(total, 8));
        total = _mm_add_epi32(total, _mm_srli_si128(total, 4));
        dst[b].d = peak / 127.0f;
        dst[b].s = dst[b].d * static_cast<float>(_mm_cvtsi128_si32(total));
    }
}

const Kernels avx2{Backend::AVX2, quantize_avx2, multiply<BlockQ4_1>, multiply<BlockQ5_1>};

}  // namespace qgemv::detail
