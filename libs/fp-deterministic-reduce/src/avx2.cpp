// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>

namespace fp_reduce::detail {

Lanes<float> avx_neumaier(const float* x, std::size_t n) noexcept {
    auto sum = _mm256_setzero_ps();
    auto error = _mm256_setzero_ps();
    const auto sign = _mm256_set1_ps(-0.0f);
    while (n >= 8) {
        const auto a = _mm256_loadu_ps(x);
        const auto next = _mm256_add_ps(sum, a);
        const auto swap = _mm256_cmp_ps(_mm256_andnot_ps(sign, sum),
                                        _mm256_andnot_ps(sign, a), _CMP_LT_OQ);
        const auto large = _mm256_blendv_ps(sum, a, swap);
        const auto small = _mm256_blendv_ps(a, sum, swap);
        error = _mm256_add_ps(error, _mm256_add_ps(_mm256_sub_ps(large, next), small));
        sum = next;
        x += 8;
        n -= 8;
    }
    Lanes<float> lanes;
    _mm256_storeu_ps(lanes.sums, sum);
    _mm256_storeu_ps(lanes.errors, error);
    return lanes;
}

Lanes<double> avx_neumaier(const double* x, std::size_t n) noexcept {
    auto sum = _mm256_setzero_pd();
    auto error = _mm256_setzero_pd();
    const auto sign = _mm256_set1_pd(-0.0);
    while (n >= 4) {
        const auto a = _mm256_loadu_pd(x);
        const auto next = _mm256_add_pd(sum, a);
        const auto swap = _mm256_cmp_pd(_mm256_andnot_pd(sign, sum),
                                        _mm256_andnot_pd(sign, a), _CMP_LT_OQ);
        const auto large = _mm256_blendv_pd(sum, a, swap);
        const auto small = _mm256_blendv_pd(a, sum, swap);
        error = _mm256_add_pd(error, _mm256_add_pd(_mm256_sub_pd(large, next), small));
        sum = next;
        x += 4;
        n -= 4;
    }
    Lanes<double> lanes;
    _mm256_storeu_pd(lanes.sums, sum);
    _mm256_storeu_pd(lanes.errors, error);
    return lanes;
}

namespace {
inline __m256d load4(const float* x) noexcept {
    return _mm256_cvtps_pd(_mm_loadu_ps(x));
}

template<class Pair>
inline double block(Pair pair) noexcept {
    const auto result = block_trees(pair, [](__m256d a, __m256d b) {
        return _mm256_add_pd(a, b);
    });
    double lanes[4];
    _mm256_storeu_pd(lanes, result);
    return finish_block(lanes);
}
}  // namespace

double avx_sum_block(const float* x, const float*) noexcept {
    return block([&](int i) {
        return _mm256_add_pd(load4(x + i), load4(x + i + 4));
    });
}

double avx_dot_block(const float* x, const float* y) noexcept {
    return block([&](int i) {
        // A product of two finite binary32 numbers is exact in binary64.
        // This FMA therefore rounds at precisely the scalar pair addition.
        const auto second = _mm256_mul_pd(load4(x + i + 4), load4(y + i + 4));
        return _mm256_fmadd_pd(load4(x + i), load4(y + i), second);
    });
}

}  // namespace fp_reduce::detail
