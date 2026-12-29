// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace dspark::detail {
void avx2(const Matrix& w, const Activations& x, float* out, std::size_t start, std::size_t end) {
    project(w, x, out, start, end, [](__m256i magnitude, __m256i weights) {
        // Each adjacent pair is bounded by 2 * 127 * 127 < INT16_MAX.
        const auto pairs = _mm256_maddubs_epi16(magnitude, weights);
        return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    });
}
} // namespace dspark::detail
