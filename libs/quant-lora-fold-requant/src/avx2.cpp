#include "detail.hpp"

#include <bit>
#include <immintrin.h>

namespace qlfr::detail {

namespace {

// Four consecutive normal half multipliers, expanded without F16C.
__m256d scales(int first) noexcept {
    const auto bits = _mm_add_epi32(_mm_set1_epi32(first + (112 << 10)),
                                    _mm_setr_epi32(0, 1, 2, 3));
    return _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(bits, 13)));
}

__m256d accumulate_error(__m256d v, __m256d d, __m256d inv, __m256d cost) noexcept {
    const auto q = _mm256_round_pd(_mm256_mul_pd(v, inv),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const auto error = _mm256_fnmadd_pd(q, d, v);
    return _mm256_fmadd_pd(error, error, cost);
}

} // namespace

// In this interval every nearest code fits [-127,127]. Each lane scores
// one scale in input order. Reject a group once all partial sums lose.
int scan_q8(std::span<const float> x, int first, int end, double& best, int& winner) noexcept {
    const auto one = _mm256_set1_pd(1.0);
    for (; first + 8 <= end && best > 0; first += 8) {
        const auto lo = scales(first);
        const auto hi = scales(first + 4);
        const auto inv_lo = _mm256_div_pd(one, lo);
        const auto inv_hi = _mm256_div_pd(one, hi);
        auto a = _mm256_setzero_pd();
        auto b = a;
        const auto cutoff = _mm256_set1_pd(best);
        std::size_t i = 0;
        do {
            const auto stop = i + (x.size() - i < 8 ? x.size() - i : 8);
            for (; i < stop; ++i) {
                const auto v = _mm256_set1_pd(x[i]);
                a = accumulate_error(v, lo, inv_lo, a);
                b = accumulate_error(v, hi, inv_hi, b);
            }
            const auto lower = _mm256_min_pd(a, b);
            if (!_mm256_movemask_pd(_mm256_cmp_pd(lower, cutoff, _CMP_LT_OQ))) {
                break;
            }
            if (i == x.size()) {
                const auto pairs = _mm256_min_pd(lower, _mm256_permute2f128_pd(lower, lower, 1));
                const auto min_cost = _mm256_min_pd(pairs, _mm256_permute_pd(pairs, 5));
                best = _mm_cvtsd_f64(_mm256_castpd256_pd128(min_cost));
                const unsigned matches = _mm256_movemask_pd(_mm256_cmp_pd(a, min_cost, _CMP_EQ_OQ))
                    | (_mm256_movemask_pd(_mm256_cmp_pd(b, min_cost, _CMP_EQ_OQ)) << 4);
                winner = first + std::countr_zero(matches);
            }
        } while (i < x.size());
    }
    return first;
}

void add_avx2(float* block, const float* b, const float* a, std::size_t rank,
              std::size_t stride, std::size_t count, float scale) noexcept {
    const auto s = _mm256_set1_ps(scale);
    if (count == block_size) {
        __m256 d0 = _mm256_setzero_ps();
        __m256 d1 = d0;
        __m256 d2 = d0;
        __m256 d3 = d0;
        for (std::size_t k = 0; k < rank; ++k) {
            const auto t = _mm256_set1_ps(b[k]);
            const auto* p = a + k * stride;
            d0 = _mm256_fmadd_ps(t, _mm256_loadu_ps(p), d0);
            d1 = _mm256_fmadd_ps(t, _mm256_loadu_ps(p + 8), d1);
            d2 = _mm256_fmadd_ps(t, _mm256_loadu_ps(p + 16), d2);
            d3 = _mm256_fmadd_ps(t, _mm256_loadu_ps(p + 24), d3);
        }
        _mm256_storeu_ps(block, _mm256_fmadd_ps(s, d0, _mm256_loadu_ps(block)));
        _mm256_storeu_ps(block + 8, _mm256_fmadd_ps(s, d1, _mm256_loadu_ps(block + 8)));
        _mm256_storeu_ps(block + 16, _mm256_fmadd_ps(s, d2, _mm256_loadu_ps(block + 16)));
        _mm256_storeu_ps(block + 24, _mm256_fmadd_ps(s, d3, _mm256_loadu_ps(block + 24)));
        return;
    }

    std::size_t j = 0;
    for (; j + 8 <= count; j += 8) {
        auto dot = _mm256_setzero_ps();
        for (std::size_t k = 0; k < rank; ++k) {
            dot = _mm256_fmadd_ps(_mm256_set1_ps(b[k]),
                                  _mm256_loadu_ps(a + k * stride + j), dot);
        }
        _mm256_storeu_ps(block + j, _mm256_fmadd_ps(s, dot, _mm256_loadu_ps(block + j)));
    }
    if (j < count) {
        add_scalar(block + j, b, a + j, rank, stride, count - j, scale);
    }
}

} // namespace qlfr::detail
