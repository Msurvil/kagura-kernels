// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include "exp.hpp"

#include <algorithm>
#include <immintrin.h>
#include <limits>
#include <stdexcept>

namespace kld::detail {
namespace {
__m256d pow2_vector(__m128i k) {
    const auto biased = _mm_add_epi32(k, _mm_set1_epi32(1023));
    return _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepi32_epi64(biased), 52));
}

__m256d exp_vector(__m256d x) {
    x = _mm256_max_pd(x, _mm256_set1_pd(-746.0));
    const auto k = _mm256_floor_pd(_mm256_add_pd(
        _mm256_mul_pd(x, _mm256_set1_pd(log2e)), _mm256_set1_pd(0.5)));
    auto y = reduced_exp(x, k, [](double a) { return _mm256_set1_pd(a); },
        [](__m256d a, __m256d b, __m256d c) { return _mm256_fmadd_pd(a, b, c); });
    auto e = _mm256_cvttpd_epi32(k);
    const auto minimum = _mm_set1_epi32(-1022);
    if (_mm_movemask_epi8(_mm_cmpgt_epi32(minimum, e))) {
        const auto bounded = _mm_max_epi32(e, minimum);
        y = _mm256_mul_pd(y, pow2_vector(_mm_sub_epi32(e, bounded)));
        e = bounded;
    }
    return _mm256_mul_pd(y, pow2_vector(e));
}

double maximum(const float* x, std::size_t n) {
    const auto limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    auto m = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    std::size_t i = 0;
    for (; n - i >= 8; i += 8) {
        const auto v = _mm256_loadu_ps(x + i);
        const auto abs_v = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v);
        if (_mm256_movemask_ps(_mm256_cmp_ps(abs_v, limit, _CMP_LE_OQ)) != 255)
            throw std::invalid_argument("nonfinite student logit");
        m = _mm256_max_ps(m, v);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, m);
    const double best = *std::max_element(lanes, lanes + 8);
    return std::max(best, scalar.maximum(x + i, n - i));
}

double total(__m256d v) {
    double a[4];
    _mm256_storeu_pd(a, v);
    return (a[0] + a[1]) + (a[2] + a[3]);
}

Stats weights(const float* x, double* out, std::size_t n, double m, double inv_t) {
    auto mass = _mm256_setzero_pd();
    auto shifted = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; n - i >= 4; i += 4) {
        const auto v = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        const auto z = _mm256_mul_pd(_mm256_sub_pd(v, _mm256_set1_pd(m)), _mm256_set1_pd(inv_t));
        const auto w = exp_vector(z);
        _mm256_storeu_pd(out + i, w);
        mass = _mm256_add_pd(mass, w);
        shifted = _mm256_add_pd(shifted, z);
    }
    Stats s{total(mass), total(shifted)};
    for (; i < n; ++i) {
        const double z = (x[i] - m) * inv_t;
        out[i] = exp_bounded(z);
        s.mass += out[i];
        s.sum_shifted += z;
    }
    return s;
}

void gradient(double* w, const double* p, std::size_t n,
              double scale, double bias, double inv_t) {
    std::size_t i = 0;
    for (; n - i >= 4; i += 4) {
        const auto q = _mm256_mul_pd(_mm256_loadu_pd(w + i), _mm256_set1_pd(scale));
        const auto target = p ? _mm256_loadu_pd(p + i) : _mm256_set1_pd(bias);
        const auto g = _mm256_mul_pd(_mm256_sub_pd(q, target), _mm256_set1_pd(inv_t));
        _mm256_storeu_pd(w + i, g);
    }
    for (; i < n; ++i) w[i] = (w[i] * scale - (p ? p[i] : bias)) * inv_t;
}
} // namespace
const Kernels avx2{maximum, weights, gradient};
} // namespace kld::detail
