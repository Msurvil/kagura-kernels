// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace mxfp4::detail {
namespace {
struct Vnni {
    static inline __m256i dot(__m256i x, __m256i w) noexcept {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, w);
    }

    static inline __m256i pair(__m256i x, __m256i a, __m256i b) noexcept {
        return _mm256_hadd_epi32(dot(x, a), dot(x, b));
    }
};
} // namespace

void vnni(const Projection& p) noexcept { run_tiles<Simd<Vnni>>(p); }
} // namespace mxfp4::detail
