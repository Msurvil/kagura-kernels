#include "kernels.hpp"

#include <immintrin.h>
#include <type_traits>

namespace prefill::detail {
namespace {

template<bool Upper>
inline __m256 endpoints(const float* values, const float* minima, std::size_t i,
                        __m256i sign) noexcept {
    const __m256 hi = _mm256_loadu_ps(values + i);
    if constexpr (Upper) {
        const __m256 lo = _mm256_loadu_ps(minima + i);
        return _mm256_castsi256_ps(_mm256_blendv_epi8(
            _mm256_castps_si256(hi), _mm256_castps_si256(lo), sign));
    }
    return hi;
}

template<bool Upper, class T>
void accumulate(std::span<const float> q, const float* values, const float* minima,
                T* out) noexcept {
    static_assert(width == 16);
    __m256 a = _mm256_setzero_ps(), b = a;
    __m256d x = _mm256_setzero_pd(), y = x, z = x, w = x;
    for (std::size_t d = 0; d < q.size(); ++d) {
        const __m256 query = _mm256_set1_ps(q[d]);
        const __m256i sign = _mm256_srai_epi32(_mm256_castps_si256(query), 31);
        const __m256 left = endpoints<Upper>(values, minima, d * width, sign);
        const __m256 right = endpoints<Upper>(values, minima, d * width + 8, sign);
        if constexpr (std::is_same_v<T, double>) {
            const __m256d v = _mm256_set1_pd(static_cast<double>(q[d]));
            x = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm256_castps256_ps128(left)), x);
            y = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm256_extractf128_ps(left, 1)), y);
            z = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm256_castps256_ps128(right)), z);
            w = _mm256_fmadd_pd(v, _mm256_cvtps_pd(_mm256_extractf128_ps(right, 1)), w);
        } else {
            a = _mm256_fmadd_ps(query, left, a);
            b = _mm256_fmadd_ps(query, right, b);
        }
    }
    if constexpr (std::is_same_v<T, double>) {
        _mm256_storeu_pd(out, x);
        _mm256_storeu_pd(out + 4, y);
        _mm256_storeu_pd(out + 8, z);
        _mm256_storeu_pd(out + 12, w);
    } else {
        _mm256_storeu_ps(out, a);
        _mm256_storeu_ps(out + 8, b);
    }
}

} // namespace

template<class T>
void avx2_tile(std::span<const float> q, const float* values, const float* minima,
               T* out) noexcept {
    if (minima) {
        accumulate<true>(q, values, minima, out);
    } else {
        accumulate<false>(q, values, nullptr, out);
    }
}

template void avx2_tile(std::span<const float>, const float*, const float*, double*) noexcept;
template void avx2_tile(std::span<const float>, const float*, const float*, float*) noexcept;

} // namespace prefill::detail
