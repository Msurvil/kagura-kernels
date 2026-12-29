// SPDX-License-Identifier: MIT
#include <immintrin.h>

namespace {
inline __m256i dot(__m256i acc, __m256i weights, __m256i x) noexcept {
    // At most 2 * 30 * 128 per signed short, so maddubs never saturates.
    const auto partial = _mm256_maddubs_epi16(weights, x);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(partial, _mm256_set1_epi16(1)));
}
} // namespace
#include "simd.hpp"

iq1s::detail::Kernels iq1s::detail::avx2(std::size_t m) noexcept {
    return simd_kernels(m);
}
