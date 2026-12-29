#include "detail.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <immintrin.h>
#include <limits>

namespace mixed_kld::detail {
namespace {

using Vec = __m256d;
static_assert(std::bit_cast<std::uint64_t>(1.0) == (1023ULL << 52));

inline Vec splat(double x) { return _mm256_set1_pd(x); }

inline Vec load(const float* x) { return _mm256_cvtps_pd(_mm_loadu_ps(x)); }

inline double total(Vec x) {
    const auto pairs = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pairs, _mm_unpackhi_pd(pairs, pairs)));
}

constexpr auto coefficients = [] {
    std::array<double, 14> a{1};
    double factorial = 1;
    for (std::size_t i = 1; i < a.size(); ++i) {
        factorial *= static_cast<double>(i);
        a[i] = 1.0 / factorial;
    }
    return a;
}();

// x <= 0. Reduce to |r| <= ln(2)/2, then evaluate the even and odd
// parts of exp(r) independently to keep two FMA chains in flight.
inline Vec exp_shifted(Vec x) {
    if (_mm256_movemask_pd(_mm256_cmp_pd(x, splat(-708.0), _CMP_LT_OQ))) {
        alignas(32) double lanes[4];
        _mm256_store_pd(lanes, x);
        for (double& v : lanes) v = std::exp(v);
        return _mm256_load_pd(lanes);
    }
    const Vec n = _mm256_round_pd(_mm256_mul_pd(x, splat(std::numbers::log2e)),
                                  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const Vec residual = _mm256_fnmadd_pd(n, splat(std::numbers::ln2), x);
    const Vec r = _mm256_fnmadd_pd(n, splat(2.3190468138462996e-17), residual);
    const Vec r2 = _mm256_mul_pd(r, r);
    Vec even = splat(coefficients[12]);
    Vec odd = splat(coefficients[13]);
    for (int i = 10; i >= 0; i -= 2) {
        even = _mm256_fmadd_pd(even, r2, splat(coefficients[i]));
        odd = _mm256_fmadd_pd(odd, r2, splat(coefficients[i + 1]));
    }
    const auto biased = _mm256_cvttpd_epi32(_mm256_add_pd(n, splat(1023)));
    const auto bits = _mm256_slli_epi64(_mm256_cvtepi32_epi64(biased), 52);
    return _mm256_mul_pd(_mm256_fmadd_pd(odd, r, even), _mm256_castsi256_pd(bits));
}

// log((p+q)/2). Extract the binary exponent, including the division by two,
// and reduce the significand to [1/sqrt(2), sqrt(2)]. In this interval the
// series for 2*atanh((f-1)/(f+1)) has |argument| < 0.172.
inline Vec log_mixture(Vec sum) {
    if (_mm256_movemask_pd(_mm256_cmp_pd(sum, splat(std::numeric_limits<double>::min()),
                                         _CMP_LT_OQ))) {
        alignas(32) double lanes[4];
        _mm256_store_pd(lanes, sum);
        for (double& v : lanes) v = v == 0 ? 0 : std::log(v) - std::numbers::ln2;
        return _mm256_load_pd(lanes);
    }
    const auto bits = _mm256_castpd_si256(sum);
    const auto fraction = _mm256_and_si256(bits, _mm256_set1_epi64x((1LL << 52) - 1));
    Vec f = _mm256_or_pd(_mm256_castsi256_pd(fraction), splat(1));
    // Insert the exponent into the low bits of 2^52 for integer-to-double conversion.
    const Vec shifted = _mm256_castsi256_pd(_mm256_srli_epi64(bits, 52));
    Vec e = _mm256_sub_pd(_mm256_or_pd(shifted, splat(0x1p52)), splat(0x1p52 + 1024));
    const Vec halve = _mm256_cmp_pd(f, splat(std::numbers::sqrt2), _CMP_GT_OQ);
    f = _mm256_blendv_pd(f, _mm256_mul_pd(f, splat(0.5)), halve);
    e = _mm256_add_pd(e, _mm256_and_pd(halve, splat(1)));
    const Vec z = _mm256_div_pd(_mm256_sub_pd(f, splat(1)), _mm256_add_pd(f, splat(1)));
    const Vec z2 = _mm256_mul_pd(z, z);
    Vec poly = splat(1.0 / 19);
    for (int k = 17; k >= 1; k -= 2) {
        poly = _mm256_fmadd_pd(poly, z2, splat(1.0 / k));
    }
    const Vec log_f = _mm256_mul_pd(_mm256_add_pd(z, z), poly);
    return _mm256_fmadd_pd(e, splat(std::numbers::ln2), log_f);
}

inline Vec log_probs(const Row& row, std::size_t i) {
    const Vec centered = _mm256_sub_pd(load(row.logits.data() + i), splat(row.peak));
    return _mm256_sub_pd(centered, splat(row.log_sum));
}

inline Vec probs(const Row& row, std::size_t i) {
    return _mm256_mul_pd(_mm256_loadu_pd(row.weights + i), splat(row.scale));
}

struct PairAccumulator {
    Vec forward = _mm256_setzero_pd();
    Vec reverse = _mm256_setzero_pd();
    Vec jsd_twice = _mm256_setzero_pd();

    void add(Vec p, Vec lp, Vec q, Vec lq) {
        const Vec diff = _mm256_sub_pd(lp, lq);
        forward = _mm256_fmadd_pd(p, diff, forward);
        reverse = _mm256_fnmadd_pd(q, diff, reverse);
        const Vec lm = log_mixture(_mm256_add_pd(p, q));
        const Vec a = _mm256_mul_pd(p, _mm256_sub_pd(lp, lm));
        const Vec both = _mm256_fmadd_pd(q, _mm256_sub_pd(lq, lm), a);
        const Vec equal = _mm256_cmp_pd(lp, lq, _CMP_EQ_OQ);
        jsd_twice = _mm256_add_pd(jsd_twice, _mm256_andnot_pd(equal, both));
    }

    PairSums sums() const { return {total(forward), total(reverse), total(jsd_twice) * 0.5}; }
};

} // namespace

double avx2_normalize(Logits x, double peak, double* weights) {
    Vec sum = _mm256_setzero_pd();
    Vec error = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 4 <= x.size(); i += 4) {
        const Vec w = exp_shifted(_mm256_sub_pd(load(x.data() + i), splat(peak)));
        if (weights) _mm256_storeu_pd(weights + i, w);
        const Vec corrected = _mm256_sub_pd(w, error);
        const Vec next = _mm256_add_pd(sum, corrected);
        error = _mm256_sub_pd(_mm256_sub_pd(next, sum), corrected);
        sum = next;
    }
    double result = total(sum);
    for (; i < x.size(); ++i) {
        const double w = std::exp(static_cast<double>(x[i]) - peak);
        if (weights) weights[i] = w;
        result += w;
    }
    return result;
}

Sums avx2_compare(const Row& fp, const Row& mid, const Row& c) {
    PairAccumulator first, second;
    Vec baseline = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 4 <= c.logits.size(); i += 4) {
        const Vec p = probs(fp, i), m = probs(mid, i), q = probs(c, i);
        const Vec lp = log_probs(fp, i), lm = log_probs(mid, i), lq = log_probs(c, i);
        first.add(p, lp, q, lq);
        second.add(m, lm, q, lq);
        baseline = _mm256_fmadd_pd(p, _mm256_sub_pd(lp, lm), baseline);
    }
    Sums sums{first.sums(), second.sums(), total(baseline)};
    for (; i < c.logits.size(); ++i) add_token(sums, fp, mid, c, i);
    return sums;
}

void avx2_write_logs(const Row& row, double* output) {
    std::size_t i = 0;
    for (; i + 4 <= row.logits.size(); i += 4) {
        _mm256_storeu_pd(output + i, log_probs(row, i));
    }
    for (; i < row.logits.size(); ++i) output[i] = row.log_prob(i);
}

} // namespace mixed_kld::detail
