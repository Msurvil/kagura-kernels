// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace avx_iq1m::detail {
namespace {

struct Avx2Dot {
    static __m256i prepare(__m256i u, __m256i) noexcept { return u; }

    static __m256i add(__m256i sum, __m256i u, __m256i q, __m256i s) noexcept {
        // Apply the scale after maddubs so no pair can saturate (2*9*128).
        const auto pairs = _mm256_maddubs_epi16(u, q);
        return _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, s));
    }
};

} // namespace

void avx2(MatrixView w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    dispatch<Avx2Dot>(w, x, y, m);
}

} // namespace avx_iq1m::detail
