// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace iq2s::detail {
void avx2(const MatrixView& w, std::size_t tokens, const BlockQ8K* x, float* y) noexcept {
    run_batch<2>(w, tokens, x, y, [](__m256i u, __m256i s) {
        return _mm256_maddubs_epi16(u, s);
    });
}
} // namespace iq2s::detail
