// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace avxq::detail {
namespace {
struct VnniDot {
    static __m256i apply(__m256i magnitudes, __m256i weights) noexcept {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), magnitudes, weights);
    }
};
} // namespace

void avx_vnni(Problem<BlockQ4_0> p) noexcept { multiply_simd<VnniDot>(p); }
void avx_vnni(Problem<BlockQ5_0> p) noexcept { multiply_simd<VnniDot>(p); }

} // namespace avxq::detail
