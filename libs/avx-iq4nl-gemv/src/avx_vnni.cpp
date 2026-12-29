// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace iq4nl::detail {
namespace {
struct VnniDot {
    static __m256i apply(__m256i magnitudes, __m256i signed_weights) noexcept {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), magnitudes, signed_weights);
    }
};
} // namespace

void avx_vnni(MatrixViewIQ4NL w, const BlockQ8_0* x, std::size_t m, float* y) noexcept {
    simd<VnniDot>(w, x, m, y);
}
} // namespace iq4nl::detail
