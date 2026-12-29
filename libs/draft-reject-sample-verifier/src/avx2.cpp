#include "detail.hpp"

#include <bit>
#include <immintrin.h>

namespace draft_reject::detail {
namespace {

template<bool residual>
double prefix(const double* p, const double* q, double* cdf, std::size_t n) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    __m256d base = zero;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d w = _mm256_loadu_pd(p + i);
        if constexpr (residual) {
            w = _mm256_max_pd(_mm256_sub_pd(w, _mm256_loadu_pd(q + i)), zero);
        }

        // [a, a+b, c, c+d], then carry the first pair across the lane boundary.
        const __m256d even = _mm256_permute_pd(w, 0);
        const __m256d pairs = _mm256_add_pd(w, _mm256_blend_pd(zero, even, 0xa));
        const __m256d ab = _mm256_permute4x64_pd(pairs, 0x55);
        const __m256d local = _mm256_add_pd(pairs, _mm256_blend_pd(zero, ab, 0xc));
        _mm256_storeu_pd(cdf + i, _mm256_add_pd(base, local));
        // Only this addition depends on the previous block's total.
        base = _mm256_add_pd(base, _mm256_permute4x64_pd(local, 0xff));
    }
    double total = _mm_cvtsd_f64(_mm256_castpd256_pd128(base));
    for (; i < n; ++i) {
        total += weight<residual>(p, q, i);
        cdf[i] = total;
    }
    return total;
}

} // namespace

double prefix_avx2(const double* p, const double* q, double* cdf, std::size_t n) noexcept {
    return q ? prefix<true>(p, q, cdf, n) : prefix<false>(p, q, cdf, n);
}

Token inverse_avx2(const double* cdf, std::size_t n, double unit, double mass) noexcept {
    const std::size_t first = locate<4>(cdf, n, unit, mass);
    if (first + 4 > n) {
        return static_cast<Token>(first + locate<1>(cdf + first, n - first, unit, mass));
    }
    const __m256d delta = _mm256_fnmadd_pd(_mm256_set1_pd(unit), _mm256_set1_pd(mass),
                                           _mm256_loadu_pd(cdf + first));
    const __m256d above = _mm256_cmp_pd(delta, _mm256_setzero_pd(), _CMP_GT_OQ);
    const auto mask = static_cast<unsigned>(_mm256_movemask_pd(above));
    return static_cast<Token>(first + std::countr_zero(mask));
}

} // namespace draft_reject::detail
