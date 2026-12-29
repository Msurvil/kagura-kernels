#pragma once
#include "simd_act.hpp"

#include <immintrin.h>

namespace simd_act::detail {
using Vec = __m256;

inline Vec load(const float* input) { return _mm256_loadu_ps(input); }
inline Vec load(const bf16* input) {
    const auto raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}
inline void store(float* output, Vec v) { _mm256_storeu_ps(output, v); }
inline void store(bf16* output, Vec v) {
    const auto u = _mm256_castps_si256(v);
    const auto top = _mm256_srli_epi32(u, 16);
    const auto odd = _mm256_and_si256(top, _mm256_set1_epi32(1));
    const auto bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
    const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
    const auto nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff)),
                                         _mm256_set1_epi32(0x7f800000));
    const auto bits = _mm256_blendv_epi8(rounded, _mm256_or_si256(top, _mm256_set1_epi32(0x40)), nan);
    const auto packed = _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(output), packed);
}

} // namespace simd_act::detail
