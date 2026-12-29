// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace iq4nl::detail {
namespace {
struct Avx2Dot {
    static __m256i apply(__m256i magnitudes, __m256i signed_weights) noexcept {
        // Pair sums are bounded by 2 * 128 * 127 = 32512, so saturation is impossible.
        const auto pairs = _mm256_maddubs_epi16(magnitudes, signed_weights);
        return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    }
};
} // namespace

void avx2(MatrixViewIQ4NL w, const BlockQ8_0* x, std::size_t m, float* y) noexcept {
    simd<Avx2Dot>(w, x, m, y);
}
} // namespace iq4nl::detail
