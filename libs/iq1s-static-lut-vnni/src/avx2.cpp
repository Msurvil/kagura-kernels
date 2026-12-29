// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace iq1s::detail {
namespace {

struct Avx2Dot {
    __m256i weights, scale;

    Avx2Dot(__m256i w, int odd) noexcept
        : weights(w), scale(_mm256_set1_epi16(static_cast<short>(odd))) {}

    __m256i add(__m256i acc, __m256i x) const noexcept {
        const __m256i pairs16 = _mm256_maddubs_epi16(weights, x);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs16, scale));
    }
};

} // namespace

void avx2_baseline(MatrixView matrix, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    run<Avx2Dot, false>(matrix, m, x, y);
}

void avx2_deferred(MatrixView matrix, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    run<Avx2Dot, true>(matrix, m, x, y);
}

} // namespace iq1s::detail
