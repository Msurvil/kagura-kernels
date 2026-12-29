#include "detail.hpp"

#include <cstddef>
#include <immintrin.h>

namespace qmse::detail {
namespace {

double reduce(__m256d v) noexcept {
    const __m256d swapped = _mm256_permute4x64_pd(v, _MM_SHUFFLE(1, 0, 3, 2));
    const __m128d pair = _mm256_castpd256_pd128(_mm256_add_pd(v, swapped));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

template<bool Weighted>
Sums accumulate(const Group& group, const Quantizer& quantizer) noexcept {
    const __m256d lo = _mm256_set1_pd(quantizer.clip_lo);
    const __m256d hi = _mm256_set1_pd(quantizer.clip_hi);
    const __m256d offset = _mm256_set1_pd(quantizer.offset);
    const __m256d step = _mm256_set1_pd(quantizer.scale);
    const __m256d divisor = _mm256_set1_pd(quantizer.scale == 0.0 ? 1.0 : quantizer.scale);
    const __m256d first = _mm256_set1_pd(quantizer.code_min);
    const __m256d last = _mm256_set1_pd(quantizer.code_max);
    __m256d error = _mm256_setzero_pd();
    __m256d dot = _mm256_setzero_pd();
    __m256d norm_q = _mm256_setzero_pd();
    // Every supported group size is divisible by four. No alignment is required.
    for (std::size_t i = 0; i < group.values.size(); i += 4) {
        const __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(group.values.data() + i));
        const __m256d clipped = _mm256_min_pd(hi, _mm256_max_pd(lo, x));
        const __m256d u = _mm256_div_pd(_mm256_sub_pd(clipped, offset), divisor);
        const __m256d k = _mm256_round_pd(u, _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
        __m256d q = _mm256_add_pd(offset, _mm256_mul_pd(step, k));
        // Decode the two boundary codes to the exact endpoints, as in Quantizer::decode.
        q = _mm256_blendv_pd(q, lo, _mm256_cmp_pd(k, first, _CMP_LE_OQ));
        q = _mm256_blendv_pd(q, hi, _mm256_cmp_pd(k, last, _CMP_GE_OQ));
        const __m256d delta = _mm256_sub_pd(x, q);
        __m256d e = _mm256_mul_pd(delta, delta);
        __m256d d = _mm256_mul_pd(x, q);
        __m256d n = _mm256_mul_pd(q, q);
        if constexpr (Weighted) {
            const __m256d w = _mm256_cvtps_pd(_mm_loadu_ps(group.importance.data() + i));
            e = _mm256_mul_pd(w, e);
            d = _mm256_mul_pd(w, d);
            n = _mm256_mul_pd(w, n);
        }
        error = _mm256_add_pd(error, e);
        dot = _mm256_add_pd(dot, d);
        norm_q = _mm256_add_pd(norm_q, n);
    }
    return {reduce(error), reduce(dot), reduce(norm_q)};
}

} // namespace

Sums avx2_sums(const Group& group, const Quantizer& quantizer) noexcept {
    return group.importance.empty() ? accumulate<false>(group, quantizer)
                                    : accumulate<true>(group, quantizer);
}

} // namespace qmse::detail
