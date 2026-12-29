#include "dot.hpp"

#include <cmath>
#include <immintrin.h>

namespace moe::detail {

float dot_avx2(const float* x, const float* y, std::uint32_t n) noexcept {
    __m256 a = _mm256_setzero_ps();
    __m256 b = _mm256_setzero_ps();
    std::uint32_t i = 0;
    for (; n - i >= 16; i += 16) {
        a = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), a);
        b = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8), b);
    }
    if (n - i >= 8) {
        a = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), a);
        i += 8;
    }
    const __m256 pairs = _mm256_add_ps(a, b);
    __m128 sums = _mm_add_ps(_mm256_castps256_ps128(pairs), _mm256_extractf128_ps(pairs, 1));
    sums = _mm_add_ps(sums, _mm_movehl_ps(sums, sums));
    sums = _mm_add_ss(sums, _mm_shuffle_ps(sums, sums, _MM_SHUFFLE(1, 1, 1, 1)));
    float value = _mm_cvtss_f32(sums);
    for (; i < n; ++i) {
        value = std::fma(x[i], y[i], value);
    }
    return value;
}

} // namespace moe::detail
