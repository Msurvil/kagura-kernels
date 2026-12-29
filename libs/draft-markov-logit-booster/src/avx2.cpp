#include "kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <immintrin.h>
#include <numbers>

namespace draft_markov::detail {
namespace {

constexpr std::size_t width = 8;

float maximum_avx2(Input values) noexcept {
    const float minus_inf = -std::numeric_limits<float>::infinity();
    __m256 best = _mm256_set1_ps(minus_inf);
    __m256 invalid = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + width <= values.size(); i += width) {
        const __m256 chunk = _mm256_loadu_ps(values.data() + i);
        invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(chunk, chunk, _CMP_UNORD_Q));
        best = _mm256_max_ps(best, chunk);
    }
    if (_mm256_movemask_ps(invalid)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float lanes[width];
    _mm256_storeu_ps(lanes, best);
    float result = *std::max_element(lanes, lanes + width);
    for (; i < values.size(); ++i) {
        if (std::isnan(values[i])) {
            return values[i];
        }
        result = std::max(result, values[i]);
    }
    return result;
}

void shift_avx2(Input input, Output output, float shift) noexcept {
    const __m256 offset = _mm256_set1_ps(shift);
    std::size_t i = 0;
    for (; i + width <= input.size(); i += width) {
        const __m256 x = _mm256_loadu_ps(input.data() + i);
        _mm256_storeu_ps(output.data() + i, _mm256_add_ps(x, offset));
    }
    for (; i < input.size(); ++i) {
        output[i] = input[i] + shift;
    }
}

void candidates_avx2(Input input, Output output, Ids ids, const SparseBias& bias,
                     Fusion fusion) noexcept {
    const __m256 offset = _mm256_set1_ps(fusion.offset);
    const __m256 base = _mm256_set1_ps(fusion.correction(0));
    std::size_t i = 0;
    for (; i + width <= input.size(); i += width) {
        const __m256i tokens = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids.data() + i));
        __m256 corrections = base;
        for (const auto& entry : bias.entries()) {
            const __m256i token = _mm256_set1_epi32(std::bit_cast<int>(entry.token));
            const __m256 hit = _mm256_castsi256_ps(_mm256_cmpeq_epi32(tokens, token));
            const __m256 delta = _mm256_set1_ps(fusion.correction(entry.log_delta));
            corrections = _mm256_blendv_ps(corrections, delta, hit);
        }
        const __m256 x = _mm256_add_ps(_mm256_loadu_ps(input.data() + i), offset);
        _mm256_storeu_ps(output.data() + i, _mm256_add_ps(x, corrections));
    }
    for (; i < input.size(); ++i) {
        output[i] = (input[i] + fusion.offset) + fusion.correction(bias.delta(ids[i]));
    }
}

// Inputs are nonpositive. Reduce x to n*ln(2) + r with |r| <= ln(2)/2.
// Split ln(2) so the first product is exact throughout the exponent range.
__m256 exp_negative(__m256 x) noexcept {
    constexpr float high = 0.693115234375f;
    constexpr float low = static_cast<float>(std::numbers::ln2 - high);
    x = _mm256_max_ps(x, _mm256_set1_ps(-104.0f));
    const __m256 scaled = _mm256_mul_ps(x, _mm256_set1_ps(std::numbers::log2e_v<float>));
    const __m256 n = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(high)));
    r = _mm256_sub_ps(r, _mm256_mul_ps(n, _mm256_set1_ps(low)));

    // Taylor expansion through r^7. The first omitted term is below 6e-9.
    __m256 polynomial = _mm256_set1_ps(1.0f / 5040.0f);
    for (float coefficient : {1.0f / 720, 1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) {
        polynomial = _mm256_add_ps(_mm256_set1_ps(coefficient), _mm256_mul_ps(r, polynomial));
    }

    // Construct 2^(n+24) as a normal float, then rescale to include subnormals.
    const __m256i exponent = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127 + 24));
    const __m256 power = _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23));
    return _mm256_mul_ps(_mm256_mul_ps(polynomial, power), _mm256_set1_ps(0x1p-24f));
}

void normalize_avx2(Output scores, float maximum) noexcept {
    const __m256 peak = _mm256_set1_ps(maximum);
    __m256d lo = _mm256_setzero_pd();
    __m256d hi = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + width <= scores.size(); i += width) {
        const __m256 x = _mm256_sub_ps(_mm256_loadu_ps(scores.data() + i), peak);
        const __m256 weight = exp_negative(x);
        _mm256_storeu_ps(scores.data() + i, weight);
        lo = _mm256_add_pd(lo, _mm256_cvtps_pd(_mm256_castps256_ps128(weight)));
        hi = _mm256_add_pd(hi, _mm256_cvtps_pd(_mm256_extractf128_ps(weight, 1)));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, _mm256_add_pd(lo, hi));
    double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < scores.size(); ++i) {
        scores[i] = std::exp(scores[i] - maximum);
        sum += scores[i];
    }
    const float inverse = static_cast<float>(1.0 / sum);
    const __m256 scale = _mm256_set1_ps(inverse);
    i = 0;
    for (; i + width <= scores.size(); i += width) {
        const __m256 x = _mm256_loadu_ps(scores.data() + i);
        _mm256_storeu_ps(scores.data() + i, _mm256_mul_ps(x, scale));
    }
    for (; i < scores.size(); ++i) {
        scores[i] *= inverse;
    }
}

} // namespace

const Kernels avx2_kernels{maximum_avx2, shift_avx2, candidates_avx2, normalize_avx2};

} // namespace draft_markov::detail
