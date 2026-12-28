// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace iq4xs::detail {
namespace {
struct Avx2Ops {
    static __m256i table(__m256i lut) noexcept { return lut; }
    static __m256i factor(int scale) noexcept {
        return _mm256_set1_epi16(static_cast<short>(scale));
    }
    static __m256i dot(__m256i w, __m256i a, __m256i ls) noexcept {
        // Move the sign off the activation, so even -128 is valid. Pair sums
        // cannot saturate since 2 * 128 * 127 < 32768.
        const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(w, a));
        return _mm256_madd_epi16(pairs, ls);
    }
    static __m256i correct(__m256i sum, __m256i, const BlockQ8K&) noexcept { return sum; }
};
} // namespace

void avx2(MatrixView w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    run<Avx2Ops>(w, x, y, m);
}
} // namespace iq4xs::detail
