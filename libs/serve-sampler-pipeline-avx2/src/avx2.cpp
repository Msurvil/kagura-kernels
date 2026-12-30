#include "kernels.hpp"

#include <bit>
#include <cmath>
#include <immintrin.h>

namespace serve_sampler::detail {
namespace {

Status argmax(std::span<const float> scores, Ranked& best) noexcept {
    const auto upper = _mm256_set1_ps(infinity);
    auto invalid = _mm256_setzero_ps();
    auto peak = _mm256_set1_ps(-infinity);
    const std::size_t end = scores.size() / 8 * 8;
    for (std::size_t i = 0; i < end; i += 8) {
        const auto x = _mm256_loadu_ps(scores.data() + i);
        invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(x, upper, _CMP_NLT_UQ));
        peak = _mm256_max_ps(peak, x);
    }
    if (_mm256_movemask_ps(invalid)) {
        return Status::invalid_logit;
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, peak);
    float maximum = *std::max_element(lanes, lanes + 8);
    for (std::size_t i = end; i < scores.size(); ++i) {
        if (!(scores[i] < infinity)) {
            return Status::invalid_logit;
        }
        maximum = std::max(maximum, scores[i]);
    }
    if (maximum == -infinity) {
        return Status::all_masked;
    }

    // The first set bit in the first matching block wins across all ties.
    const auto target = _mm256_set1_ps(maximum);
    for (std::size_t i = 0; i < end; i += 8) {
        const auto x = _mm256_loadu_ps(scores.data() + i);
        const unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(x, target, _CMP_EQ_OQ));
        if (mask) {
            best = {maximum, static_cast<TokenId>(i + std::countr_zero(mask))};
            return Status::ok;
        }
    }
    const float* first = scores.data() + end;
    const float* match = std::find(first, scores.data() + scores.size(), maximum);
    best = {maximum, static_cast<TokenId>(match - scores.data())};
    return Status::ok;
}

Status select(std::span<const float> scores, TopK& top) noexcept {
    const auto upper = _mm256_set1_ps(infinity);
    auto invalid = _mm256_setzero_ps();
    std::size_t i = 0;
    for (const auto end = scores.size() / 8 * 8; i < end; i += 8) {
        const auto x = _mm256_loadu_ps(scores.data() + i);
        invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(x, upper, _CMP_NLT_UQ));
        const auto cut = _mm256_set1_ps(top.threshold());
        unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(x, cut, _CMP_GT_OQ));
        while (mask) {
            const auto index = i + std::countr_zero(mask);
            top.offer(scores[index], static_cast<TokenId>(index));
            mask &= mask - 1;
        }
    }
    if (_mm256_movemask_ps(invalid)) {
        return Status::invalid_logit;
    }
    for (; i < scores.size(); ++i) {
        if (!(scores[i] < infinity)) {
            return Status::invalid_logit;
        }
        top.offer(scores[i], static_cast<TokenId>(i));
    }
    return top.size() == 0 ? Status::all_masked : Status::ok;
}

// For nonpositive x, reduce x = k*ln(2) + r with |r| <= ln(2)/2.
// Two parts of ln(2) keep cancellation error low even for large |k|.
__m256d fast_exp(__m256d x) noexcept {
    x = _mm256_max_pd(x, _mm256_set1_pd(-746.0));
    const auto k = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto r = _mm256_fnmadd_pd(k, _mm256_set1_pd(0.6931471805599453), x);
    r = _mm256_fnmadd_pd(k, _mm256_set1_pd(2.3190468138462996e-17), r);

    // Degree 13 Taylor polynomial evaluated with one rounding per step.
    auto p = _mm256_set1_pd(1.0 / 6227020800.0);
    constexpr double coefficients[]{
        1.0 / 479001600, 1.0 / 39916800, 1.0 / 3628800, 1.0 / 362880,
        1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6,
        0.5, 1.0, 1.0};
    for (double coefficient : coefficients) {
        p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(coefficient));
    }

    // Shift the exponent by 512 so the last multiplication also handles
    // subnormal outputs. Values below exp(-746) round to zero in binary64.
    const auto exponent = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(k));
    const auto bits = _mm256_slli_epi64(_mm256_add_epi64(exponent, _mm256_set1_epi64x(1535)), 52);
    return _mm256_mul_pd(_mm256_mul_pd(p, _mm256_castsi256_pd(bits)),
                         _mm256_set1_pd(0x1p-512));
}

std::size_t weights(Ranked* items, double* mass, std::size_t n, float peak,
                    const Parameters& params, Math math) noexcept {
    const auto maximum = _mm256_set1_pd(peak);
    const auto temperature = _mm256_set1_pd(params.temperature);
    const auto cutoff = _mm256_set1_pd(params.min_p);
    std::size_t kept = 0;
    for (std::size_t i = 0; i < n; i += 4) {
        const auto count = std::min<std::size_t>(n - i, 4);
        // Pad the last block so equal scores always use the same exponential.
        const auto scores = _mm256_setr_pd(items[i].score,
                                            count > 1 ? items[i + 1].score : peak,
                                            count > 2 ? items[i + 2].score : peak,
                                            count > 3 ? items[i + 3].score : peak);
        const auto scaled = _mm256_div_pd(_mm256_sub_pd(scores, maximum), temperature);
        __m256d w;
        double lanes[4];
        if (math == Math::fast) {
            w = fast_exp(scaled);
        } else {
            _mm256_storeu_pd(lanes, scaled);
            for (double& lane : lanes) {
                lane = std::exp(lane);
            }
            w = _mm256_loadu_pd(lanes);
        }
        // The peak has weight 1. Comparing before normalization cancels
        // the common denominator and avoids a separate Min-P pass.
        const auto pass = _mm256_and_pd(_mm256_cmp_pd(w, cutoff, _CMP_GE_OQ),
                                        _mm256_cmp_pd(w, _mm256_setzero_pd(), _CMP_GT_OQ));
        unsigned mask = _mm256_movemask_pd(pass) & ((1u << count) - 1);
        _mm256_storeu_pd(lanes, w);
        while (mask) {
            const auto lane = std::countr_zero(mask);
            mass[kept] = lanes[lane];
            items[kept++] = items[i + lane];
            mask &= mask - 1;
        }
    }
    return kept;
}

void normalize(double* mass, std::size_t n, double inverse) noexcept {
    const auto scale = _mm256_set1_pd(inverse);
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const auto w = _mm256_loadu_pd(mass + i);
        _mm256_storeu_pd(mass + i, _mm256_mul_pd(w, scale));
    }
    scalar.normalize(mass + i, n - i, inverse);
}

} // namespace

const Kernels avx2{argmax, select, weights, normalize};

} // namespace serve_sampler::detail
