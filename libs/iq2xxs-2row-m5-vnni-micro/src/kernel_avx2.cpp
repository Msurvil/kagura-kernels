#include "internal.hpp"
#include <immintrin.h>

namespace iq2xxs::detail {
void quantize_avx2(const float* x, BlockQ8K* out, size_t count) noexcept {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256i reorder = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (size_t b = 0; b < count; ++b, x += block_size) {
        __m256 hi0 = _mm256_setzero_ps(), hi1 = hi0, hi2 = hi0, hi3 = hi0;
        for (size_t i = 0; i < block_size; i += 32) {
            hi0 = _mm256_max_ps(hi0, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)));
            hi1 = _mm256_max_ps(hi1, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i + 8)));
            hi2 = _mm256_max_ps(hi2, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i + 16)));
            hi3 = _mm256_max_ps(hi3, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i + 24)));
        }
        const __m256 h = _mm256_max_ps(_mm256_max_ps(hi0, hi1), _mm256_max_ps(hi2, hi3));
        __m128 v = _mm_max_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        v = _mm_max_ps(v, _mm_movehl_ps(v, v));
        v = _mm_max_ss(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 1, 1, 1)));
        const float d = out[b].d = q8_scale(_mm_cvtss_f32(v));
        const __m256 inv = _mm256_set1_ps(d ? 1.0f / d : 0.0f);
        for (size_t i = 0; i < block_size; i += 32) {
            const auto cvt = [inv](const float* p) {
                return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), inv));
            };
            const __m256i lo = _mm256_packs_epi32(cvt(x + i), cvt(x + i + 8));
            const __m256i hi = _mm256_packs_epi32(cvt(x + i + 16), cvt(x + i + 24));
            const __m256i bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi), reorder);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs + i), bytes);
        }
    }
}
} // namespace iq2xxs::detail

#define IQ2XXS_USE_VNNI 0
#include "kernel_simd.hpp"
