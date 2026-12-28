// SPDX-License-Identifier: MIT
#include "vnni_ops.hpp"

namespace iq4xs::detail {
namespace {
inline __m256i dot_bytes(__m256i w, __m256i a) noexcept {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, a);
}
} // namespace

void vnni(MatrixView w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    run<VnniOps<dot_bytes>>(w, x, y, m);
}
} // namespace iq4xs::detail
