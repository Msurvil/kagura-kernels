// SPDX-License-Identifier: MIT
#include "fft_kernel.hpp"
#include <immintrin.h>

namespace audio_mel::detail {

static inline __m256d reverse_lanes(__m256d x) {
    return _mm256_permute4x64_pd(x, _MM_SHUFFLE(0, 1, 2, 3));
}

void fft_avx2(std::size_t m, double* re, double* im, const double* wr, const double* wi) {
    // All half-stages are multiples of four after the two fused scalar stages.
    for (std::size_t h = 4; h < m; h *= 2) {
        for (std::size_t base = 0; base < m; base += 2 * h) {
            for (std::size_t j = 0; j < h; j += 4) {
                const auto a = base + j, b = a + h, t = h - 1 + j;
                const auto ar = _mm256_loadu_pd(re + a);
                const auto ai = _mm256_loadu_pd(im + a);
                const auto br = _mm256_loadu_pd(re + b);
                const auto bi = _mm256_loadu_pd(im + b);
                const auto c = _mm256_loadu_pd(wr + t);
                const auto s = _mm256_loadu_pd(wi + t);
                const auto x = _mm256_fmsub_pd(c, br, _mm256_mul_pd(s, bi));
                const auto y = _mm256_fmadd_pd(s, br, _mm256_mul_pd(c, bi));
                _mm256_storeu_pd(re + a, _mm256_add_pd(ar, x));
                _mm256_storeu_pd(im + a, _mm256_add_pd(ai, y));
                _mm256_storeu_pd(re + b, _mm256_sub_pd(ar, x));
                _mm256_storeu_pd(im + b, _mm256_sub_pd(ai, y));
            }
        }
    }

    re[m] = re[0];
    im[m] = im[0];
    const auto half = _mm256_set1_pd(0.5);
    for (std::size_t k = 0; k < m / 2; k += 4) {
        const auto b = m - k - 3, t = m - 1 + k;
        const auto ar = _mm256_loadu_pd(re + k);
        const auto ai = _mm256_loadu_pd(im + k);
        const auto br = reverse_lanes(_mm256_loadu_pd(re + b));
        const auto bi = reverse_lanes(_mm256_loadu_pd(im + b));
        const auto er = _mm256_mul_pd(half, _mm256_add_pd(ar, br));
        const auto ei = _mm256_mul_pd(half, _mm256_sub_pd(ai, bi));
        const auto dr = _mm256_mul_pd(half, _mm256_sub_pd(ar, br));
        const auto di = _mm256_mul_pd(half, _mm256_add_pd(ai, bi));
        const auto c = _mm256_loadu_pd(wr + t);
        const auto s = _mm256_loadu_pd(wi + t);
        const auto x = _mm256_fmadd_pd(s, dr, _mm256_mul_pd(c, di));
        const auto y = _mm256_fmsub_pd(s, di, _mm256_mul_pd(c, dr));
        _mm256_storeu_pd(re + k, _mm256_add_pd(er, x));
        _mm256_storeu_pd(im + k, _mm256_add_pd(ei, y));
        _mm256_storeu_pd(re + b, reverse_lanes(_mm256_sub_pd(er, x)));
        _mm256_storeu_pd(im + b, reverse_lanes(_mm256_sub_pd(y, ei)));
    }
    im[m / 2] = -im[m / 2];
}

}  // namespace audio_mel::detail
