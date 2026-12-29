#include "kernels.hpp"

#include <bit>
#include <cstdint>
#include <immintrin.h>

namespace fpverify::detail {
namespace {

using D = __m256d;
inline D splat(double x) { return _mm256_set1_pd(x); }
inline D load(const float* p) { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
inline D absolute(D x) { return _mm256_andnot_pd(splat(-0.0), x); }

inline double sum(D x) {
    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

inline double maximum(D x) {
    const auto pair = _mm_max_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_max_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

// Each lane keeps its five largest samples. The global top five must be among
// those 40 values. Resolve their indices in order with packed equality scans.
Top top_avx2(Values x) {
    const auto sentinel = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256 a = sentinel, b = sentinel, c = sentinel, d = sentinel, e = sentinel;
    __m256 bad = _mm256_setzero_ps();
    const __m256 exponent = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const std::size_t end = x.size() & ~std::size_t{7};
    for (std::size_t i = 0; i < end; i += 8) {
        const auto v = _mm256_loadu_ps(x.data() + i);
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(_mm256_and_ps(v, exponent), exponent, _CMP_EQ_OQ));
        // Once the lists fill, most blocks cannot improve any of them.
        if (!_mm256_movemask_ps(_mm256_cmp_ps(v, e, _CMP_GT_OQ))) continue;
        const auto v1 = _mm256_min_ps(a, v);
        a = _mm256_max_ps(a, v);
        const auto v2 = _mm256_min_ps(b, v1);
        b = _mm256_max_ps(b, v1);
        const auto v3 = _mm256_min_ps(c, v2);
        c = _mm256_max_ps(c, v2);
        const auto v4 = _mm256_min_ps(d, v3);
        d = _mm256_max_ps(d, v3);
        e = _mm256_max_ps(e, v4);
    }
    if (_mm256_movemask_ps(bad)) nonfinite();
    Top top;
    alignas(32) float candidates[40];
    _mm256_store_ps(candidates, a);
    _mm256_store_ps(candidates + 8, b);
    _mm256_store_ps(candidates + 16, c);
    _mm256_store_ps(candidates + 24, d);
    _mm256_store_ps(candidates + 32, e);
    for (std::size_t i = 0; i < std::min(end, std::size_t{40}); ++i)
        top.add(candidates[i], 0);
    for (std::size_t i = end; i < x.size(); ++i) {
        if ((std::bit_cast<std::uint32_t>(x[i]) & 0x7f800000u) == 0x7f800000u) nonfinite();
        top.add(x[i], 0);
    }
    for (std::size_t j = 0; j < top.count; ++j) {
        std::size_t i = (j && top.value[j] == top.value[j - 1]) ? top.rank.indices[j - 1] + 1 : 0;
        const auto target = _mm256_set1_ps(top.value[j]);
        for (; i + 8 <= x.size(); i += 8) {
            const auto eq = _mm256_cmp_ps(_mm256_loadu_ps(x.data() + i), target, _CMP_EQ_OQ);
            const auto mask = static_cast<unsigned>(_mm256_movemask_ps(eq));
            if (mask) {
                i += static_cast<std::size_t>(std::countr_zero(mask));
                break;
            }
        }
        while (i < x.size() && x[i] != top.value[j]) ++i;
        top.rank.indices[j] = i;
    }
    return top;
}

template<int N>
inline D reciprocal() {
    constexpr double c = 1.0 / N;
#ifdef __clang__
    // Keep these constants as memory operands. Hoisting all the broadcasts
    // at once causes Clang to spill the live KL and JS accumulators.
    static const volatile D packed{c, c, c, c};
    return packed;
#else
    return splat(c);
#endif
}

// exp for nonpositive shifted float logits, widened before subtraction.
// x = n ln(2) + r, |r| <= ln(2)/2. Degree 12 gives a truncation error
// below 3e-16. Construct 2^(n+54) so even subnormal results scale safely.
inline D exp_shifted(D x) {
    x = _mm256_max_pd(x, splat(-746.0));
    const D n = _mm256_round_pd(_mm256_mul_pd(x, splat(std::numbers::log2e)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    D r = _mm256_fnmadd_pd(n, splat(ln2), x);
    r = _mm256_fnmadd_pd(n, splat(2.3190468138462996e-17), r);
    D t = reciprocal<479001600>();
    t = _mm256_fmadd_pd(t, r, reciprocal<39916800>());
    t = _mm256_fmadd_pd(t, r, reciprocal<3628800>());
    t = _mm256_fmadd_pd(t, r, reciprocal<362880>());
    t = _mm256_fmadd_pd(t, r, reciprocal<40320>());
    t = _mm256_fmadd_pd(t, r, reciprocal<5040>());
    t = _mm256_fmadd_pd(t, r, reciprocal<720>());
    t = _mm256_fmadd_pd(t, r, reciprocal<120>());
    t = _mm256_fmadd_pd(t, r, reciprocal<24>());
    t = _mm256_fmadd_pd(t, r, reciprocal<6>());
    t = _mm256_fmadd_pd(t, r, splat(0.5));
    t = _mm256_fmadd_pd(t, r, splat(1.0));
    t = _mm256_fmadd_pd(t, r, splat(1.0));
    // At 2^52 the low significand bits encode integral increments exactly.
    const auto bits = _mm256_castpd_si256(_mm256_add_pd(n, splat(0x1p52 + 1023 + 54)));
    const D scale = _mm256_castsi256_pd(_mm256_slli_epi64(bits, 52));
    return _mm256_mul_pd(_mm256_mul_pd(t, splat(0x1p-54)), scale);
}

// log(2 hi / (hi + lo)) = 2 atanh((hi - lo)/(3 hi + lo)).
// The ratio is at most 1/3, so the omitted terms contribute < 1.3e-16.
inline D log_mixture(D a, D b) {
    const D hi = _mm256_max_pd(a, b), lo = _mm256_min_pd(a, b);
    const D denom = _mm256_max_pd(_mm256_fmadd_pd(hi, splat(3), lo),
                                  splat(std::numeric_limits<double>::min()));
    const D z = _mm256_div_pd(_mm256_sub_pd(hi, lo), denom);
    const D z2 = _mm256_mul_pd(z, z);
    D t = reciprocal<29>();
    t = _mm256_fmadd_pd(t, z2, reciprocal<27>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<25>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<23>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<21>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<19>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<17>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<15>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<13>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<11>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<9>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<7>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<5>());
    t = _mm256_fmadd_pd(t, z2, reciprocal<3>());
    t = _mm256_fmadd_pd(t, z2, splat(1));
    return _mm256_mul_pd(_mm256_add_pd(z, z), t);
}

double normalizer(Values p, double max) {
    const auto end = p.size() & ~std::size_t{3};
    D acc = _mm256_setzero_pd();
    for (std::size_t i = 0; i < end; i += 4) {
        const D shifted = _mm256_sub_pd(load(p.data() + i), splat(max));
        acc = _mm256_add_pd(acc, exp_shifted(shifted));
    }
    double result = sum(acc);
    for (std::size_t i = end; i < p.size(); ++i) result += std::exp(p[i] - max);
    return result;
}

} // namespace

void exp_avx2(const float* four, double* out) {
    _mm256_storeu_pd(out, exp_shifted(load(four)));
}

VectorMetrics vector_avx2(Values p, Values q) {
    D vdot = _mm256_setzero_pd(), vp2 = vdot, vq2 = vdot, verr = vdot, vmax_abs = vdot;
    const auto end = p.size() & ~std::size_t{3};
    for (std::size_t i = 0; i < end; i += 4) {
        const D a = load(p.data() + i), b = load(q.data() + i);
        const D d = _mm256_sub_pd(a, b);
        vdot = _mm256_fmadd_pd(a, b, vdot);
        vp2 = _mm256_fmadd_pd(a, a, vp2);
        vq2 = _mm256_fmadd_pd(b, b, vq2);
        verr = _mm256_fmadd_pd(d, d, verr);
        vmax_abs = _mm256_max_pd(vmax_abs, absolute(d));
    }
    Sums sums{sum(vdot), sum(vp2), sum(vq2), sum(verr), maximum(vmax_abs)};
    for (std::size_t i = end; i < p.size(); ++i) sums.add(p[i], q[i]);
    return sums.finish(p.size());
}

LogitMetrics logit_avx2(Values p, Values q) {
    Top pt = top_avx2(p), qt = top_avx2(q);
    const double mp = pt.value[0], mq = qt.value[0];
    const double sp = normalizer(p, mp), sq = normalizer(q, mq);
    const double offset = std::log(sq) - std::log(sp);
    const auto end = p.size() & ~std::size_t{3};
    D kl = _mm256_setzero_pd(), js2 = kl;
    for (std::size_t i = 0; i < end; i += 4) {
        const D x = _mm256_sub_pd(load(p.data() + i), splat(mp));
        const D y = _mm256_sub_pd(load(q.data() + i), splat(mq));
        const D ratio = _mm256_add_pd(_mm256_sub_pd(x, y), splat(offset));
        const D a = _mm256_mul_pd(exp_shifted(x), splat(1 / sp));
        const D b = _mm256_mul_pd(exp_shifted(y), splat(1 / sq));
        kl = _mm256_fmadd_pd(a, ratio, kl);
        const D correction = _mm256_mul_pd(_mm256_min_pd(a, b), absolute(ratio));
        const D contribution = _mm256_fmsub_pd(_mm256_add_pd(a, b), log_mixture(a, b), correction);
        js2 = _mm256_add_pd(js2, contribution);
    }
    Divergence result{sum(kl), sum(js2)};
    for (std::size_t i = end; i < p.size(); ++i) {
        const double x = p[i] - mp, y = q[i] - mq;
        result.add(std::exp(x) / sp, std::exp(y) / sq, (x - y) + offset);
    }
    return result.finish(pt, qt);
}

} // namespace fpverify::detail
