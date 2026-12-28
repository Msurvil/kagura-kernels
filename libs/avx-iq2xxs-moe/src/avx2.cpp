// SPDX-License-Identifier: MIT
#include "simd.hpp"

#include <limits>

namespace iq2xxs::detail {
void avx2_gemv(MatrixView w, const BlockQ8* x, float* y, std::size_t m) noexcept {
    simd_gemv(w, x, y, m);
}

void avx2_quantize(const float* x, BlockQ8* out, std::size_t groups) noexcept {
    const auto sign = _mm256_set1_ps(-0.0f);
    for (std::size_t s = 0; s < groups; ++s, x += Q8_K) {
        const auto a = _mm256_loadu_ps(x);
        const auto b = _mm256_loadu_ps(x + 8);
        const auto c = _mm256_loadu_ps(x + 16);
        const auto e = _mm256_loadu_ps(x + 24);
        const auto ab = _mm256_max_ps(_mm256_andnot_ps(sign, a), _mm256_andnot_ps(sign, b));
        const auto ce = _mm256_max_ps(_mm256_andnot_ps(sign, c), _mm256_andnot_ps(sign, e));
        const auto peak = _mm256_max_ps(ab, ce);
        auto h = _mm_max_ps(_mm256_castps256_ps128(peak), _mm256_extractf128_ps(peak, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_shuffle_ps(h, h, _MM_SHUFFLE(1, 1, 1, 1)));
        const float d = _mm_cvtss_f32(h) / 127.0f;
        if (d < std::numeric_limits<float>::min()) {
            scalar_quantize(x, out + s, 1);
            continue;
        }
        out[s].d = d;
        const auto inv = _mm256_set1_ps(1.0f / d);
        const auto qa = _mm256_cvtps_epi32(_mm256_mul_ps(a, inv));
        const auto qb = _mm256_cvtps_epi32(_mm256_mul_ps(b, inv));
        const auto qc = _mm256_cvtps_epi32(_mm256_mul_ps(c, inv));
        const auto qe = _mm256_cvtps_epi32(_mm256_mul_ps(e, inv));
        const auto packed = _mm256_packs_epi16(_mm256_packs_epi32(qa, qb), _mm256_packs_epi32(qc, qe));
        // Both packs work independently on 128-bit halves. Restore input order.
        const auto ordered = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[s].qs), ordered);
    }
}
} // namespace iq2xxs::detail
