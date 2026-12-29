// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace iq1s::detail {
namespace {

struct VnniDot {
    __m256i weights;

    // Two unsigned weights share each word. Neither byte can exceed 30,
    // so word multiplication scales both independently without a carry.
    VnniDot(__m256i w, int odd) noexcept
        : weights(_mm256_mullo_epi16(w, _mm256_set1_epi16(static_cast<short>(odd)))) {}

    __m256i add(__m256i acc, __m256i x) const noexcept {
        return _mm256_dpbusd_avx_epi32(acc, weights, x);
    }
};

} // namespace

void vnni_baseline(MatrixView matrix, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    run<VnniDot, false>(matrix, m, x, y);
}

void vnni_deferred(MatrixView matrix, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    run<VnniDot, true>(matrix, m, x, y);
}

} // namespace iq1s::detail
