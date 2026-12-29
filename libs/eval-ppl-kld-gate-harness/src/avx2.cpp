#include "internal.hpp"

#include <bit>
#include <limits>
#include <immintrin.h>
#include <numbers>

namespace ppl_gate::detail {
namespace {

using Vec = __m256d;

inline Vec broadcast(double x) { return _mm256_set1_pd(x); }

inline Vec centered(const float* x, double maximum) {
    return _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x)), broadcast(maximum));
}

// All arguments are nonpositive. Reduce x to n*ln(2) + r with |r| <= ln(2)/2.
// Degree 13 leaves a Taylor remainder below 6e-18 on this interval.
inline Vec exp_negative(Vec x) {
    const Vec bounded = _mm256_max_pd(x, broadcast(-700.0));
    const Vec n = _mm256_round_pd(_mm256_mul_pd(bounded, broadcast(std::numbers::log2e)),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    Vec r = _mm256_fnmadd_pd(n, broadcast(std::numbers::ln2), bounded);
    r = _mm256_fnmadd_pd(n, broadcast(2.3190468138462996e-17), r);
    Vec p = broadcast(1.0 / 6227020800.0);
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 479001600.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 39916800.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 3628800.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 362880.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 40320.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 5040.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, r, broadcast(0.5));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0));
    p = _mm256_fmadd_pd(p, r, broadcast(1.0));

    const auto powers = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(n));
    const auto biased = _mm256_add_epi64(powers, _mm256_set1_epi64x(1023));
    const Vec scale = _mm256_castsi256_pd(_mm256_slli_epi64(biased, 52));
    return _mm256_and_pd(_mm256_mul_pd(p, scale), _mm256_cmp_pd(x, bounded, _CMP_EQ_OQ));
}

// log((p+q)/2) via log(m) = 2 atanh((m-1)/(m+1)) for 1/sqrt(2) <= m <= sqrt(2).
// When both probabilities vanish the corresponding lane has zero weight.
inline Vec log_mixture(Vec sum) {
    const auto bits = _mm256_castpd_si256(sum);
    const auto exponents = _mm256_srli_epi64(bits, 52);
    const Vec encoded = _mm256_castsi256_pd(
        _mm256_or_si256(exponents, _mm256_castpd_si256(broadcast(0x1p52))));
    Vec exponent = _mm256_sub_pd(encoded, broadcast(0x1p52 + 1024.0));
    Vec m = _mm256_castsi256_pd(_mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi64x(0x000fffffffffffffLL)),
        _mm256_castpd_si256(broadcast(1.0))));
    const Vec upper = _mm256_cmp_pd(m, broadcast(std::numbers::sqrt2), _CMP_GT_OQ);
    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, broadcast(0.5)), upper);
    exponent = _mm256_add_pd(exponent, _mm256_and_pd(upper, broadcast(1.0)));
    const Vec z = _mm256_div_pd(_mm256_sub_pd(m, broadcast(1.0)), _mm256_add_pd(m, broadcast(1.0)));
    const Vec t = _mm256_mul_pd(z, z);
    Vec p = broadcast(1.0 / 21);
    p = _mm256_fmadd_pd(p, t, broadcast(1.0 / 19));
    p = _mm256_fmadd_pd(p, t, broadcast(1.0 / 17));
    p = _mm256_fmadd_pd(p, t, broadcast(1.0 / 15));
    p = _mm256_fmadd_pd(p, t, broadcast(1.0 / 13));
    p = _mm256_fmadd_pd(p, t, broadcast(1.0 / 11));
    p = _mm256_fmadd_pd(p, t, broadcast(1.0 / 9));
    p = _mm256_fmadd_pd(p, t, broadcast(1.0 / 7));
    p = _mm256_fmadd_pd(p, t, broadcast(1.0 / 5));
    p = _mm256_fmadd_pd(p, t, broadcast(1.0 / 3));
    p = _mm256_fmadd_pd(p, t, broadcast(1.0));
    return _mm256_fmadd_pd(exponent, broadcast(std::numbers::ln2), _mm256_mul_pd(_mm256_add_pd(z, z), p));
}

struct Accumulator {
    Vec total = _mm256_setzero_pd();
    Vec error = _mm256_setzero_pd();

    void add(Vec value) {
        const Vec corrected = _mm256_sub_pd(value, error);
        const Vec next = _mm256_add_pd(total, corrected);
        error = _mm256_sub_pd(_mm256_sub_pd(next, total), corrected);
        total = next;
    }

    double reduce() const {
        double lanes[4];
        _mm256_storeu_pd(lanes, total);
        return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    }
};

}  // namespace

// Both heaps are full on entry. Their cutoffs can only increase, so a lane
// rejected at the start of a block cannot enter either heap later in that block.
void rank_blocks(std::span<const float> ref, std::span<const float> cand,
                 Ranking& ranking, std::size_t& position) {
    const auto sign = _mm256_set1_ps(-0.0f);
    const auto maximum = _mm256_set1_ps(std::numeric_limits<float>::max());
    for (; position + 8 <= ref.size(); position += 8) {
        const auto r = _mm256_loadu_ps(ref.data() + position);
        const auto c = _mm256_loadu_ps(cand.data() + position);
        const auto keep_r = _mm256_cmp_ps(r, _mm256_set1_ps(ranking.reference.front().value), _CMP_GT_OQ);
        const auto keep_c = _mm256_cmp_ps(c, _mm256_set1_ps(ranking.candidate.front().value), _CMP_GT_OQ);
        // Route infinities and unordered lanes to the same validation as scalar inputs.
        const auto bad_r = _mm256_cmp_ps(_mm256_andnot_ps(sign, r), maximum, _CMP_NLE_UQ);
        const auto bad_c = _mm256_cmp_ps(_mm256_andnot_ps(sign, c), maximum, _CMP_NLE_UQ);
        const auto lanes = _mm256_or_ps(_mm256_or_ps(keep_r, keep_c), _mm256_or_ps(bad_r, bad_c));
        auto mask = static_cast<unsigned>(_mm256_movemask_ps(lanes));
        while (mask) {
            const auto i = position + std::countr_zero(mask);
            ranking.visit(ref[i], cand[i], i);
            mask &= mask - 1;
        }
    }
}

Divergence vector_divergence(const Logits& inputs, Pair log_sums) {
    Accumulator kl, jsd;
    std::size_t i = 0;
    for (; i + 4 <= inputs.reference.size(); i += 4) {
        const Vec lp = _mm256_sub_pd(centered(inputs.reference.data() + i, inputs.ref_max),
                                     broadcast(log_sums.ref));
        const Vec lq = _mm256_sub_pd(centered(inputs.candidate.data() + i, inputs.cand_max),
                                     broadcast(log_sums.cand));
        const Vec p = exp_negative(lp);
        const Vec q = exp_negative(lq);
        kl.add(_mm256_mul_pd(p, _mm256_sub_pd(lp, lq)));
        const Vec lm = log_mixture(_mm256_add_pd(p, q));
        const Vec both = _mm256_fmadd_pd(p, _mm256_sub_pd(lp, lm),
                                         _mm256_mul_pd(q, _mm256_sub_pd(lq, lm)));
        jsd.add(_mm256_and_pd(both, _mm256_cmp_pd(lp, lq, _CMP_NEQ_OQ)));
    }
    const auto tail = scalar_divergence(inputs, log_sums, i);
    return {kl.reduce() + tail.kl, 0.5 * jsd.reduce() + tail.jsd};
}

}  // namespace ppl_gate::detail
