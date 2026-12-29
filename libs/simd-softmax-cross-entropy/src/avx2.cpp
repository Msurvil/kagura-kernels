// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <bit>
#include <immintrin.h>

namespace simd_ce::detail {
namespace {

using Vec = __m256d;
inline Vec splat(double x) noexcept { return _mm256_set1_pd(x); }
inline Vec abs_vec(Vec x) noexcept { return _mm256_andnot_pd(splat(-0.0), x); }

inline double sum(Vec x) noexcept {
    const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

inline Vec pow2_integer(Vec n) noexcept {
    const auto biased = _mm256_cvttpd_epi32(_mm256_add_pd(n, splat(1023)));
    return _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepi32_epi64(biased), 52));
}

struct Exponential {
    Vec value;
    Vec quadratic;
};

// Only nonpositive arguments are needed. Reduce x = n*ln(2) + r, then
// exp(r) = 1 + r + r^2*quadratic on |r| <= ln(2)/2. The first omitted
// Taylor term is below 5e-18. Retain the remainder for close KL pairs.
inline Exponential exp_negative(Vec x) noexcept {
    x = _mm256_max_pd(x, splat(-746));
    const Vec n = _mm256_round_pd(_mm256_mul_pd(x, splat(std::numbers::log2e)),
                                  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    Vec r = _mm256_fnmadd_pd(n, splat(std::numbers::ln2), x);
    r = _mm256_fnmadd_pd(n, splat(2.3190468138462996e-17), r);
    const Vec rr = _mm256_mul_pd(r, r);
    // Interleave even and odd powers to shorten the dependency chains.
    Vec even = splat(1.0 / 479001600);
    Vec odd = splat(1.0 / 6227020800);
    even = _mm256_fmadd_pd(even, rr, splat(1.0 / 3628800));
    odd = _mm256_fmadd_pd(odd, rr, splat(1.0 / 39916800));
    even = _mm256_fmadd_pd(even, rr, splat(1.0 / 40320));
    odd = _mm256_fmadd_pd(odd, rr, splat(1.0 / 362880));
    even = _mm256_fmadd_pd(even, rr, splat(1.0 / 720));
    odd = _mm256_fmadd_pd(odd, rr, splat(1.0 / 5040));
    even = _mm256_fmadd_pd(even, rr, splat(1.0 / 24));
    odd = _mm256_fmadd_pd(odd, rr, splat(1.0 / 120));
    even = _mm256_fmadd_pd(even, rr, splat(0.5));
    odd = _mm256_fmadd_pd(odd, rr, splat(1.0 / 6));
    const Vec quadratic = _mm256_fmadd_pd(odd, r, even);
    Vec mantissa = _mm256_fmadd_pd(r, _mm256_fmadd_pd(r, quadratic, splat(1)), splat(1));
    // Split the power of two only for lanes reaching the subnormal range.
    const Vec high = _mm256_max_pd(n, splat(-1022));
    if (_mm256_movemask_pd(_mm256_cmp_pd(n, high, _CMP_LT_OQ))) {
        mantissa = _mm256_mul_pd(mantissa, pow2_integer(_mm256_sub_pd(n, high)));
    }
    return {_mm256_mul_pd(mantissa, pow2_integer(high)), quadratic};
}

template<bool Snapshot>
Partition partition(const float* data, std::size_t n, float* snapshot) noexcept {
    Partition part;
    std::size_t i = 0;
    if (n >= 4) {
        const __m128 first = _mm_loadu_ps(data);
        Vec peak = _mm256_cvtps_pd(first);
        if constexpr (Snapshot) {
            _mm_storeu_ps(snapshot, first);
        }
        Vec tail = _mm256_setzero_pd();
        const Vec limit = splat(std::numeric_limits<float>::max());
        Vec invalid = _mm256_cmp_pd(abs_vec(peak), limit, _CMP_NLE_UQ);
        for (i = 4; i <= n - 4; i += 4) {
            const __m128 row = _mm_loadu_ps(data + i);
            if constexpr (Snapshot) {
                _mm_storeu_ps(snapshot + i, row);
            }
            const Vec x = _mm256_cvtps_pd(row);
            invalid = _mm256_or_pd(invalid, _mm256_cmp_pd(abs_vec(x), limit, _CMP_NLE_UQ));
            const Vec higher = _mm256_cmp_pd(x, peak, _CMP_GT_OQ);
            const Vec neg_gap = _mm256_or_pd(_mm256_sub_pd(x, peak), splat(-0.0));
            const Vec weight = exp_negative(neg_gap).value;
            // New peak: (tail + 1) * weight. Otherwise: tail + weight.
            tail = _mm256_fmadd_pd(tail, _mm256_blendv_pd(splat(1), weight, higher), weight);
            peak = _mm256_max_pd(peak, x);
        }
        if (_mm256_movemask_pd(invalid)) {
            return {std::numeric_limits<double>::quiet_NaN(), 0};
        }
        alignas(32) double peaks[4], tails[4];
        _mm256_store_pd(peaks, peak);
        _mm256_store_pd(tails, tail);
        part = {peaks[0], tails[0]};
        for (int lane = 1; lane < 4; ++lane) {
            part.merge({peaks[lane], tails[lane]});
        }
    }
    for (; i < n; ++i) {
        const float x = data[i];
        if constexpr (Snapshot) {
            snapshot[i] = x;
        }
        part.add(x);
    }
    return part;
}

inline void add_top(Top5& top, __m128 values, std::size_t i) noexcept {
    // Once the threshold is set, most groups require no scalar insertions.
    const __m128 contenders = _mm_cmpgt_ps(values, _mm_set1_ps(top.values[4]));
    unsigned mask = static_cast<unsigned>(_mm_movemask_ps(contenders));
    if (mask) {
        float lanes[4];
        _mm_storeu_ps(lanes, values);
        do {
            const auto lane = static_cast<unsigned>(std::countr_zero(mask));
            top.add(lanes[lane], i + lane);
            mask &= mask - 1;
        } while (mask);
    }
}

// mix = z + (2-z)*log(1-z/2). Expand -log(1-z/2) = 2*atanh(w)
// with w = z/(4-z) in [0, 1/3], canceling the linear term symbolically.
inline Vec mixture_correction(Vec z) noexcept {
    const Vec w = _mm256_div_pd(z, _mm256_sub_pd(splat(4), z));
    const Vec square = _mm256_mul_pd(w, w);
    Vec series = splat(1.0 / 11);
    if (_mm256_movemask_pd(_mm256_cmp_pd(w, splat(0.04), _CMP_GT_OQ))) {
        series = splat(1.0 / 31);
        for (int divisor = 29; divisor >= 11; divisor -= 2) {
            series = _mm256_fmadd_pd(series, square, splat(1.0 / divisor));
        }
    }
    series = _mm256_fmadd_pd(series, square, splat(1.0 / 9));
    series = _mm256_fmadd_pd(series, square, splat(1.0 / 7));
    series = _mm256_fmadd_pd(series, square, splat(1.0 / 5));
    series = _mm256_fmadd_pd(series, square, splat(1.0 / 3));
    const Vec factor = _mm256_mul_pd(_mm256_sub_pd(splat(1), w), square);
    return _mm256_mul_pd(z, _mm256_fnmadd_pd(factor, series, w));
}

struct Divergences {
    Vec forward = _mm256_setzero_pd();
    Vec reverse = _mm256_setzero_pd();
    Vec js = _mm256_setzero_pd();

    void add(Vec lp, Vec lq) noexcept {
        const Vec gap = abs_vec(_mm256_sub_pd(lp, lq));
        const Vec h = exp_negative(_mm256_max_pd(lp, lq)).value;
        const auto ratio = exp_negative(_mm256_sub_pd(_mm256_setzero_pd(), gap));
        // Where the range-reduction integer is zero, use the quadratic
        // remainder directly. This preserves KL and JS even at tiny gaps.
        const Vec close = _mm256_cmp_pd(gap, splat(0.34), _CMP_LE_OQ);
        const Vec small_b = _mm256_mul_pd(_mm256_mul_pd(gap, gap), ratio.quadratic);
        const Vec z = _mm256_blendv_pd(_mm256_sub_pd(splat(1), ratio.value),
                                       _mm256_sub_pd(gap, small_b), close);
        const Vec b = _mm256_blendv_pd(_mm256_sub_pd(gap, z), small_b, close);
        const Vec c = _mm256_blendv_pd(_mm256_fnmadd_pd(gap, ratio.value, z),
                                       _mm256_fmsub_pd(gap, z, b), close);
        const Vec larger = _mm256_cmp_pd(lp, lq, _CMP_GT_OQ);
        forward = _mm256_fmadd_pd(h, _mm256_blendv_pd(c, b, larger), forward);
        reverse = _mm256_fmadd_pd(h, _mm256_blendv_pd(b, c, larger), reverse);
        js = _mm256_fmadd_pd(h, _mm256_sub_pd(c, mixture_correction(z)), js);
    }
};

}  // namespace

Partition partition_avx2(const float* data, std::size_t n, float* snapshot) noexcept {
    return snapshot ? partition<true>(data, n, snapshot) : partition<false>(data, n, nullptr);
}

void output_avx2(const float* data, float* output, std::size_t n, Normalizer norm) noexcept {
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const Vec x = _mm256_cvtps_pd(_mm_loadu_ps(data + i));
        const Vec logp = _mm256_sub_pd(_mm256_sub_pd(x, splat(norm.peak)), splat(norm.log_sum));
        _mm_storeu_ps(output + i, _mm256_cvtpd_ps(logp));
    }
    for (; i < n; ++i) {
        output[i] = static_cast<float>(-norm.loss(data[i]));
    }
}

LogitMetrics compare_avx2(const float* x, const float* y, std::size_t n,
                          Normalizer p, Normalizer q) noexcept {
    Totals totals;
    Divergences div;
    Vec xx = _mm256_setzero_pd(), yy = xx, xy = xx, squared = xx, max_diff = xx;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128 rx = _mm_loadu_ps(x + i);
        const __m128 ry = _mm_loadu_ps(y + i);
        add_top(totals.ref, rx, i);
        add_top(totals.cand, ry, i);
        const Vec dx = _mm256_cvtps_pd(rx), dy = _mm256_cvtps_pd(ry);
        const Vec diff = _mm256_sub_pd(dx, dy);
        max_diff = _mm256_max_pd(max_diff, abs_vec(diff));
        squared = _mm256_fmadd_pd(diff, diff, squared);
        xx = _mm256_fmadd_pd(dx, dx, xx);
        yy = _mm256_fmadd_pd(dy, dy, yy);
        xy = _mm256_fmadd_pd(dx, dy, xy);
        const Vec lp = _mm256_sub_pd(_mm256_sub_pd(dx, splat(p.peak)), splat(p.log_sum));
        const Vec lq = _mm256_sub_pd(_mm256_sub_pd(dy, splat(q.peak)), splat(q.log_sum));
        div.add(lp, lq);
    }
    totals.forward = sum(div.forward);
    totals.reverse = sum(div.reverse);
    totals.js = 0.5 * sum(div.js);
    totals.xx = sum(xx);
    totals.yy = sum(yy);
    totals.dot = sum(xy);
    totals.squared = sum(squared);
    alignas(32) double maxima[4];
    _mm256_store_pd(maxima, max_diff);
    totals.max_diff = *std::max_element(maxima, maxima + 4);
    for (; i < n; ++i) {
        totals.add(x[i], y[i], i, p, q);
    }
    return totals.finish(n);
}

}  // namespace simd_ce::detail
