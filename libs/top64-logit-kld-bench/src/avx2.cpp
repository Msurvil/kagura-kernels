// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <bit>
#include <immintrin.h>

namespace top64::detail {
namespace {

float select_avx2(Logits values, Selection& selection) {
    const auto limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    const auto sign = _mm256_set1_ps(-0.0f);
    auto maxima = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    std::size_t i = 0;
    for (; values.size() - i >= 8; i += 8) {
        const auto v = _mm256_loadu_ps(values.data() + i);
        maxima = _mm256_max_ps(maxima, v);
        const auto valid = _mm256_cmp_ps(_mm256_andnot_ps(sign, v), limit, _CMP_LE_OQ);
        if (_mm256_movemask_ps(valid) != 255) throw std::invalid_argument("nonfinite logit");
        if (i < k) continue;
        const auto threshold = _mm256_set1_ps(selection.heap[0].value);
        auto mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(v, threshold, _CMP_GT_OQ)));
        while (mask != 0) {
            const auto index = i + static_cast<unsigned>(std::countr_zero(mask));
            selection.offer(values[index], index);
            mask &= mask - 1;
        }
    }
    auto m = _mm_max_ps(_mm256_castps256_ps128(maxima), _mm256_extractf128_ps(maxima, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 1, 1, 1)));
    float maximum = _mm_cvtss_f32(m);
    for (; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) throw std::invalid_argument("nonfinite logit");
        maximum = std::max(maximum, values[i]);
        selection.offer(values[i], i);
    }
    return maximum;
}

inline __m256d broadcast(double value) noexcept { return _mm256_set1_pd(value); }
inline __m256d broadcast(__m256d value) noexcept { return value; }

inline __m256d scaled_exp(__m256d x) noexcept {
    x = _mm256_max_pd(x, broadcast(exp_cutoff));
    const auto n = _mm256_floor_pd(_mm256_fmadd_pd(x, broadcast(log2e), broadcast(0.5)));
    const auto r = _mm256_fnmadd_pd(n, broadcast(ln2_lo), _mm256_fnmadd_pd(n, broadcast(ln2_hi), x));
    const auto poly = exp_polynomial(r, _mm256_mul_pd(r, r), [](__m256d a, auto b, auto c) {
        return _mm256_fmadd_pd(a, broadcast(b), broadcast(c));
    });
    const auto e = _mm256_cvttpd_epi32(_mm256_add_pd(n, broadcast(exp_bias)));
    const auto scale = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepi32_epi64(e), 52));
    return _mm256_mul_pd(poly, scale);
}

inline double horizontal(__m256d v) noexcept {
    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

struct AvxAccumulator {
    __m256d maximum, lo = _mm256_setzero_pd(), hi = _mm256_setzero_pd();
    explicit AvxAccumulator(double max_value) : maximum(broadcast(max_value)) {}
    void add(const float* values) noexcept {
        const auto a = _mm256_cvtps_pd(_mm_loadu_ps(values));
        const auto b = _mm256_cvtps_pd(_mm_loadu_ps(values + 4));
        lo = _mm256_add_pd(lo, scaled_exp(_mm256_sub_pd(a, maximum)));
        hi = _mm256_add_pd(hi, scaled_exp(_mm256_sub_pd(b, maximum)));
    }
    double sum() const noexcept { return horizontal(lo) + horizontal(hi); }
};

Products products_avx2(const float* p, const float* q, const float* aligned) {
    auto dot = _mm256_setzero_pd(), pp = dot, qq = dot;
    for (std::size_t i = 0; i < k; i += 4) {
        const auto a = _mm256_cvtps_pd(_mm_loadu_ps(p + i));
        const auto b = _mm256_cvtps_pd(_mm_loadu_ps(q + i));
        const auto c = _mm256_cvtps_pd(_mm_loadu_ps(aligned + i));
        dot = _mm256_fmadd_pd(a, c, dot);
        pp = _mm256_fmadd_pd(a, a, pp);
        qq = _mm256_fmadd_pd(b, b, qq);
    }
    return {horizontal(dot), horizontal(pp), horizontal(qq)};
}

} // namespace

const Kernels avx2_kernels{select_avx2, sum_tail<AvxAccumulator>, products_avx2};

} // namespace top64::detail
