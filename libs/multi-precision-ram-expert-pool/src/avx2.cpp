// SPDX-License-Identifier: MIT
#include "simd.hpp"
#include <cmath>

namespace mpram::detail {

void quantize_avx2(const float* x, Q8* q) noexcept {
    const auto a = _mm256_loadu_ps(x);
    const auto b = _mm256_loadu_ps(x + 8);
    const auto c = _mm256_loadu_ps(x + 16);
    const auto d = _mm256_loadu_ps(x + 24);
    const auto abs = [](__m256 v) { return _mm256_andnot_ps(_mm256_set1_ps(-0.f), v); };
    const auto max8 = _mm256_max_ps(_mm256_max_ps(abs(a), abs(b)), _mm256_max_ps(abs(c), abs(d)));
    auto v = _mm_max_ps(_mm256_castps256_ps128(max8), _mm256_extractf128_ps(max8, 1));
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    const float peak = _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps(v, v, 1)));
    q->scale = peak / 127.0f;
    const float factor = peak > 0 ? 127.0f / peak : 0;
    if (!std::isfinite(factor)) {
        scalar.quantize(x, q);
        return;
    }
    const auto convert = [factor](__m256 u) {
        return _mm256_cvtps_epi32(_mm256_mul_ps(u, _mm256_set1_ps(factor)));
    };
    const auto ab = _mm256_packs_epi32(convert(a), convert(b));
    const auto cd = _mm256_packs_epi32(convert(c), convert(d));
    const auto bytes = _mm256_packs_epi16(ab, cd);
    const auto order = _mm256_setr_epi32(0,4,1,5,2,6,3,7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q->values),
                        _mm256_permutevar8x32_epi32(bytes, order));
}

const Kernels avx2{Backend::avx2, quantize_avx2, {mx_dot, iq2_dot, iq1_dot}};
} // namespace mpram::detail
