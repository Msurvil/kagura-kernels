// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <algorithm>
#include <immintrin.h>

namespace moe_route::detail {
namespace {

__m256 splat(float x) noexcept { return _mm256_set1_ps(x); }

__m256 power_of_two(__m256i n) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23));
}

// Same reduction, polynomial order and rounding points as exp_negative.
// Clamp before converting to int, including for -infinity and NaN lanes.
__m256 exp8(__m256 x) noexcept {
    x = _mm256_max_ps(x, splat(-104.0f));
    const __m256i n = _mm256_cvttps_epi32(_mm256_sub_ps(_mm256_mul_ps(x, splat(log2e)), splat(0.5f)));
    const __m256 nf = _mm256_cvtepi32_ps(n);
    const __m256 hi = _mm256_sub_ps(x, _mm256_mul_ps(nf, splat(ln2_hi)));
    const __m256 r = _mm256_sub_ps(hi, _mm256_mul_ps(nf, splat(ln2_lo)));
    __m256 p = splat(coefficients[7]);
    for (int i = 6; i >= 0; --i) {
        p = _mm256_add_ps(_mm256_mul_ps(p, r), splat(coefficients[i]));
    }
    const __m256i exponent = _mm256_max_epi32(n, _mm256_set1_epi32(-126));
    p = _mm256_mul_ps(p, power_of_two(_mm256_sub_epi32(n, exponent)));
    return _mm256_mul_ps(p, power_of_two(exponent));
}

__m256 swap_halves(__m256 v) noexcept { return _mm256_permute2f128_ps(v, v, 1); }
__m256 swap_pairs(__m256 v) noexcept { return _mm256_permute_ps(v, _MM_SHUFFLE(1, 0, 3, 2)); }
__m256 swap_neighbors(__m256 v) noexcept { return _mm256_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1)); }

bool finite_bias(const float* bias, size_t n) noexcept {
    const __m256 inf = splat(-neg_inf);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_andnot_ps(splat(-0.0f), _mm256_loadu_ps(bias + i));
        if (_mm256_movemask_ps(_mm256_cmp_ps(v, inf, _CMP_NLT_UQ))) return false;
    }
    return scalar.finite_bias(bias + i, n - i);
}

void softmax_row(const float* x, float* raw, size_t n) noexcept {
    __m256 best = splat(neg_inf);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        // MAXPS returns the second operand on unordered input.
        best = _mm256_max_ps(_mm256_loadu_ps(x + i), best);
    }
    best = _mm256_max_ps(best, swap_halves(best));
    best = _mm256_max_ps(best, swap_pairs(best));
    best = _mm256_max_ps(best, swap_neighbors(best));
    float peak = _mm256_cvtss_f32(best);
    for (; i < n; ++i) peak = std::max(peak, x[i]);
    if (!std::isfinite(peak)) return scalar.softmax(x, raw, n);

    for (i = 0; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 z = exp8(_mm256_sub_ps(v, splat(peak)));
        const __m256 nan = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
        _mm256_storeu_ps(raw + i, _mm256_blendv_ps(z, splat(neg_inf), nan));
    }
    for (; i < n; ++i) raw[i] = std::isnan(x[i]) ? neg_inf : exp_negative(x[i] - peak);
}

void sigmoid_row(const float* x, float* raw, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 z = exp8(_mm256_or_ps(v, splat(-0.0f)));
        const __m256 numerator = _mm256_blendv_ps(splat(1), z, v);
        const __m256 y = _mm256_div_ps(numerator, _mm256_add_ps(splat(1), z));
        const __m256 nan = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
        _mm256_storeu_ps(raw + i, _mm256_blendv_ps(y, splat(neg_inf), nan));
    }
    for (; i < n; ++i) raw[i] = sigmoid(x[i]);
}

struct BestTwo {
    __m256 first = splat(neg_inf);
    __m256 second = splat(neg_inf);

    void add(__m256 v) noexcept {
        second = _mm256_max_ps(second, _mm256_min_ps(first, v));
        first = _mm256_max_ps(first, v);
    }
    void merge(__m256 other_first, __m256 other_second) noexcept {
        second = _mm256_max_ps(second, other_second);
        add(other_first);
    }
};

double group_score(const float* raw, const float* bias, size_t width,
                   size_t m, float* scratch) noexcept {
    if (m > 2 || width < 8) return scalar_group_score(raw, bias, width, m, scratch);
    BestTwo best;
    size_t i = 0;
    for (; i + 8 <= width; i += 8) {
        __m256 v = _mm256_loadu_ps(raw + i);
        if (bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias + i));
        best.add(v);
    }
    best.merge(swap_halves(best.first), swap_halves(best.second));
    best.merge(swap_pairs(best.first), swap_pairs(best.second));
    best.merge(swap_neighbors(best.first), swap_neighbors(best.second));
    float first = _mm256_cvtss_f32(best.first);
    float second = _mm256_cvtss_f32(best.second);
    for (; i < width; ++i) {
        const float v = bias ? raw[i] + bias[i] : raw[i];
        second = std::max(second, std::min(first, v));
        first = std::max(first, v);
    }
    return static_cast<double>(first) + (m == 2 ? second : 0.0f);
}

// Each insertion shifts the losing suffix right by one lane. The first
// lane in that suffix receives the incoming score and expert ID.
void select(Candidates c, Route* out, size_t k) noexcept {
    if (k > 8) return scalar_select(c, out, k);
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i kth = _mm256_set1_epi32(static_cast<int>(k - 1));
    const __m256i previous = _mm256_sub_epi32(lanes, _mm256_set1_epi32(1));
    __m256 scores = splat(neg_inf);
    __m256i ids = _mm256_setzero_si256();
    auto insert_score = [&](size_t i, __m256 value) {
        const __m256i move = _mm256_castps_si256(_mm256_cmp_ps(value, scores, _CMP_GE_OQ));
        const __m256i src = _mm256_add_epi32(lanes, move);
        const __m256i shifted = _mm256_permutevar8x32_epi32(move, previous);
        const __m256i prior = _mm256_blend_epi32(shifted, _mm256_setzero_si256(), 1);
        const __m256i insert = _mm256_xor_si256(move, prior);
        scores = _mm256_blendv_ps(_mm256_permutevar8x32_ps(scores, src), value,
                                  _mm256_castsi256_ps(insert));
        ids = _mm256_blendv_epi8(_mm256_permutevar8x32_epi32(ids, src),
                                 _mm256_set1_epi32(static_cast<int>(i)), insert);
    };

    for (size_t g = 0; g < c.count; ++g) {
        const size_t start = c.start(g);
        size_t end = start + c.width;
        while (end - start >= 8) {
            end -= 8;
            __m256 candidates = _mm256_loadu_ps(c.raw + end);
            if (c.bias) candidates = _mm256_add_ps(candidates, _mm256_loadu_ps(c.bias + end));
            // The cutoff can only increase. A stale cutoff within a block
            // may admit extra insertions, which leave the top k unchanged.
            const __m256 cutoff = _mm256_permutevar8x32_ps(scores, kth);
            unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(
                _mm256_cmp_ps(candidates, cutoff, _CMP_GE_OQ)));
            while (mask) {
                const int lane = 31 - std::countl_zero(mask);
                const __m256 value = _mm256_permutevar8x32_ps(candidates, _mm256_set1_epi32(lane));
                insert_score(end + static_cast<size_t>(lane), value);
                mask ^= 1u << lane;
            }
        }
        while (end > start) {
            --end;
            insert_score(end, splat(c.score(end)));
        }
    }
    alignas(32) uint32_t result[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(result), ids);
    for (size_t i = 0; i < k; ++i) out[i].expert_id = result[i];
}

} // namespace

const Kernels avx2{finite_bias, softmax_row, sigmoid_row, group_score, select};

} // namespace moe_route::detail
