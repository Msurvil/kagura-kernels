#include "simd.hpp"

namespace vnni_draft::detail {
float avx2_dot(const Mxfp4* w, const Q8* x, std::size_t count) noexcept {
    return simd_dot(w, x, count, [](__m256i a, __m256i b) {
        // Pairwise sums are bounded by 2 * 128 * 12, safely below saturation.
        return _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1));
    });
}
} // namespace vnni_draft::detail
