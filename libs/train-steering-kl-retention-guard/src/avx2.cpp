#include "detail.hpp"

#include <bit>
#include <cstdint>
#include <immintrin.h>
#include <numbers>

namespace retention_guard::detail {
namespace {

using Vec = __m256d;
static_assert(std::bit_cast<std::uint64_t>(1.0) == (std::uint64_t{1023} << 52));

inline Vec all(double x) { return _mm256_set1_pd(x); }
inline Vec load(const float* p) { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
inline Vec absolute(Vec x) { return _mm256_andnot_pd(all(-0.0), x); }

inline double total(Vec v) {
    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

// The exponent field encodes n + 1023 for a normal binary64 power of two.
inline Vec power_two(Vec n) {
    const auto e = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(_mm256_add_pd(n, all(1023))));
    return _mm256_castsi256_pd(_mm256_slli_epi64(e, 52));
}

constexpr auto inverse_factorial = [] {
    std::array<double, 14> a{1};
    for (std::size_t i = 1; i < a.size(); ++i) a[i] = a[i - 1] / double(i);
    return a;
}();

// Reduce x <= 0 to [-ln(2)/2, ln(2)/2] before evaluating the exponential.
inline Vec exp_centered(Vec x) {
    x = _mm256_max_pd(x, all(-746));
    const auto n = _mm256_round_pd(_mm256_mul_pd(x, all(std::numbers::log2e)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    Vec r = _mm256_fnmadd_pd(n, all(std::numbers::ln2), x);
    r = _mm256_fnmadd_pd(n, all(2.3190468138462996e-17), r);
    Vec value = all(inverse_factorial[13]);
    for (int i = 12; i >= 0; --i)
        value = _mm256_fmadd_pd(value, r, all(inverse_factorial[i]));
    if (_mm256_movemask_pd(_mm256_cmp_pd(n, all(-1022), _CMP_LT_OQ))) {
        const Vec high = _mm256_max_pd(n, all(-1022));
        return _mm256_mul_pd(_mm256_mul_pd(value, power_two(_mm256_sub_pd(n, high))),
                             power_two(high));
    }
    return _mm256_mul_pd(value, power_two(n));
}

inline Vec centered_exp(const Row& row, std::size_t i, Vec delta) {
    const Vec b = _mm256_sub_pd(load(row.logits + i), all(row.peak_logit));
    return exp_centered(_mm256_add_pd(b, delta));
}

inline Vec edit(const Row& row, std::size_t i) {
    const Vec d = _mm256_sub_pd(load(row.direction + i), all(row.peak_direction));
    return _mm256_mul_pd(d, all(row.alpha));
}

Row tail(Row row, std::size_t i) {
    row.logits += i;
    row.direction += i;
    row.probabilities += i;
    row.size -= i;
    return row;
}

// Bound the length of each independent lane sum, then combine blocks with compensation.
constexpr std::size_t block = 256;

double partition(const Row& row) {
    Sum sum;
    const auto end = row.size - row.size % 4;
    for (std::size_t start = 0; start < end; start += block) {
        Vec z = all(0);
        const auto stop = std::min(start + block, end);
        for (auto i = start; i < stop; i += 4)
            z = _mm256_add_pd(z, centered_exp(row, i, edit(row, i)));
        sum.add(total(z));
    }
    sum.add(scalar_kernel.partition(tail(row, end)));
    return sum.value;
}

// log(2 max(p,q)/(p+q)) = 2 atanh(|p-q| / (p+q+2 max(p,q))).
// The argument is bounded by 1/3, including at disjoint support.
inline Vec log_share(Vec p, Vec q, Vec sum) {
    const Vec denom = _mm256_fmadd_pd(all(2), _mm256_max_pd(p, q), sum);
    const Vec nonzero = _mm256_cmp_pd(sum, all(0), _CMP_GT_OQ);
    const Vec x = _mm256_div_pd(absolute(_mm256_sub_pd(p, q)),
                                _mm256_blendv_pd(all(1), denom, nonzero));
    const Vec square = _mm256_mul_pd(x, x);
    Vec series = all(1.0 / 31);
    for (int i = 29; i >= 1; i -= 2)
        series = _mm256_fmadd_pd(series, square, all(1.0 / i));
    return _mm256_mul_pd(_mm256_add_pd(x, x), series);
}

inline void accumulate(Vec p, Vec q, Vec gap, Vec& kl, Vec& jsd) {
    const Vec r = absolute(gap);
    const Vec near_zero = _mm256_cmp_pd(r, all(0.01), _CMP_LT_OQ);
    const Vec sum = _mm256_add_pd(p, q);
    Vec k = _mm256_fmadd_pd(p, gap, _mm256_sub_pd(q, p));
    Vec j = _mm256_mul_pd(all(0.5), _mm256_fmsub_pd(sum, log_share(p, q, sum),
                                                   _mm256_mul_pd(_mm256_min_pd(p, q), r)));
    if (_mm256_movemask_pd(near_zero)) {
        const Vec t = _mm256_and_pd(gap, near_zero);
        const Vec square = _mm256_mul_pd(t, t);
        Vec poly = all(inverse_factorial[8]);
        for (int i = 7; i >= 2; --i)
            poly = _mm256_fnmadd_pd(poly, t, all(inverse_factorial[i]));
        k = _mm256_blendv_pd(k, _mm256_mul_pd(_mm256_mul_pd(p, square), poly), near_zero);
        Vec js = _mm256_fnmadd_pd(square, all(1.0 / 1152), all(1.0 / 128));
        js = _mm256_fnmadd_pd(square, js, all(1.0 / 16));
        j = _mm256_blendv_pd(j, _mm256_mul_pd(_mm256_mul_pd(sum, square), js), near_zero);
    }
    kl = _mm256_add_pd(kl, k);
    jsd = _mm256_add_pd(jsd, j);
}

Divergence reduce(const Row& row, double inverse, double offset, double target_direction) {
    Sum kl, jsd;
    const auto end = row.size - row.size % 4;
    for (std::size_t start = 0; start < end; start += block) {
        Vec k = all(0), j = all(0);
        const auto stop = std::min(start + block, end);
        for (auto i = start; i < stop; i += 4) {
            const Vec delta = edit(row, i);
            const Vec p = _mm256_loadu_pd(row.probabilities + i);
            const Vec q = _mm256_mul_pd(centered_exp(row, i, delta), all(inverse));
            accumulate(p, q, _mm256_sub_pd(all(offset), delta), k, j);
        }
        kl.add(total(k));
        jsd.add(total(j));
    }
    const auto rest = scalar_kernel.reduce(tail(row, end), inverse, offset, target_direction);
    kl.add(rest.kl);
    jsd.add(rest.jsd);
    return {kl.value, jsd.value, 0};
}

}  // namespace

const Kernel avx_kernel{partition, reduce};

}  // namespace retention_guard::detail
