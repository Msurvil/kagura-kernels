// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace dspark::detail {
void vnni(const Matrix& w, const Activations& x, float* out, std::size_t start, std::size_t end) {
    project(w, x, out, start, end, [](__m256i magnitude, __m256i weights) {
        // The _avx_ intrinsic selects VEX AVX-VNNI, including under /arch:AVX2.
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), magnitude, weights);
    });
}
} // namespace dspark::detail
