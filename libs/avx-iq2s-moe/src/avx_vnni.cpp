// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace iq2s::detail {
void avx_vnni(const MatrixView& w, std::size_t tokens, const BlockQ8K* x, float* y) noexcept {
    run_batch<4>(w, tokens, x, y, [](__m256i u, __m256i s) {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
    });
}
} // namespace iq2s::detail
