// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace avx_iq1m::detail {
namespace {

struct VnniDot : VnniWeights {
    static __m256i add(__m256i sum, __m256i scaled, __m256i q, __m256i) noexcept {
        return _mm256_dpbusd_avx_epi32(sum, scaled, q);
    }
};

} // namespace

void avx_vnni(MatrixView w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    dispatch<VnniDot>(w, x, y, m);
}

} // namespace avx_iq1m::detail
