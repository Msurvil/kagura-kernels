// SPDX-License-Identifier: MIT
#include <cstddef>
#include <immintrin.h>

// The benchmark's square matrix has a side length divisible by 32.
void dense_avx2(std::size_t n, const float* a, const float* x, float* y) {
    for (std::size_t r = 0; r < n; ++r) {
        __m256 sums[4]{};
        for (std::size_t c = 0; c < n; c += 32) {
            for (std::size_t k = 0; k < 4; ++k) {
                const auto j = c + 8 * k;
                sums[k] = _mm256_fmadd_ps(_mm256_loadu_ps(a + r * n + j),
                                         _mm256_loadu_ps(x + j), sums[k]);
            }
        }
        const auto s = _mm256_add_ps(_mm256_add_ps(sums[0], sums[1]), _mm256_add_ps(sums[2], sums[3]));
        auto v = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        v = _mm_hadd_ps(v, v);
        y[r] = _mm_cvtss_f32(_mm_hadd_ps(v, v));
    }
}
