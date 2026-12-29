#pragma once

#include <vnni/formats.hpp>

#include <cstddef>
#include <immintrin.h>

namespace vnni::detail {

// The two instruction sets differ only in how they add the tie-breaking bit.
// Use integer comparisons so even a signaling NaN with a tiny payload survives.
template<class AddParity>
inline __m256i narrow_eight(const float* src, AddParity add_parity) noexcept {
    const auto x = _mm256_castps_si256(_mm256_loadu_ps(src));
    const auto magnitude = _mm256_and_si256(x, _mm256_set1_epi32(0x7fffffff));
    const auto nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f800000));
    const auto quiet = _mm256_or_si256(x, _mm256_set1_epi32(0x00400000));
    const auto biased = _mm256_add_epi32(x, _mm256_set1_epi32(0x7fff));
    const auto rounded = add_parity(biased, x);
    // The comparison mask covers whole dwords. Select one dword at a time.
    const auto bits = _mm256_blendv_ps(_mm256_castsi256_ps(rounded), _mm256_castsi256_ps(quiet),
                                       _mm256_castsi256_ps(nan));
    return _mm256_srli_epi32(_mm256_castps_si256(bits), 16);
}

template<class AddParity>
void narrow_bf16(const float* src, std::uint16_t* dst, std::size_t n, AddParity add_parity) noexcept {
    std::size_t i = 0;
    for (; n - i >= 16; i += 16) {
        const auto lo = narrow_eight(src + i, add_parity);
        const auto hi = narrow_eight(src + i + 8, add_parity);
        // VPACKUSDW packs within each 128-bit lane. Restore source order.
        const auto packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(lo, hi), 0xd8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), packed);
    }
    if (n - i >= 8) {
        const auto v = narrow_eight(src + i, add_parity);
        const auto packed = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), packed);
        i += 8;
    }
    for (; i < n; ++i) {
        dst[i] = encode_bf16(src[i]);
    }
}

} // namespace vnni::detail
