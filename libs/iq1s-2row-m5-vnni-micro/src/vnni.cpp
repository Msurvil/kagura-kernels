// SPDX-License-Identifier: MIT
#include <immintrin.h>

namespace {
inline __m256i dot(__m256i acc, __m256i weights, __m256i x) noexcept {
#if defined(IQ1S_UNSUFFIXED_VNNI)
    return _mm256_dpbusd_epi32(acc, weights, x);
#else
    return _mm256_dpbusd_avx_epi32(acc, weights, x);
#endif
}
} // namespace
#include "simd.hpp"

iq1s::detail::Kernels iq1s::detail::vnni(std::size_t m) noexcept {
    return simd_kernels(m);
}
