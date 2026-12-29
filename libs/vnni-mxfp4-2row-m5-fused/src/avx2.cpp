// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace mxfp4::detail {
namespace {
struct Avx2 {
    static inline __m256i dot(__m256i x, __m256i w) noexcept {
        // The largest adjacent pair is 2*128*12, well below saturation.
        const auto pairs = _mm256_maddubs_epi16(x, w);
        return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    }

    static inline __m256i pair(__m256i x, __m256i a, __m256i b) noexcept {
        // Combine rows before widening. Each signed word sums at most
        // four products and is bounded by 4*128*12 = 6144.
        const auto groups = _mm256_hadd_epi16(_mm256_maddubs_epi16(x, a),
                                               _mm256_maddubs_epi16(x, b));
        return _mm256_madd_epi16(groups, _mm256_set1_epi16(1));
    }
};
} // namespace

void avx2(const Projection& p) noexcept { run_tiles<Simd<Avx2>>(p); }
} // namespace mxfp4::detail
