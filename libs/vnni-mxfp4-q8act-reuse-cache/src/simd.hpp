// SPDX-License-Identifier: MIT
#pragma once

#include "block_ops.hpp"

#include <immintrin.h>

namespace mxfp4::detail {

inline std::int32_t horizontal_sum(__m256i v) noexcept {
    auto x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 8));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 4));
    return _mm_cvtsi128_si32(x);
}

struct BiasedE2M1 {
    // Add 12 to the doubled E2M1 values for unsigned-by-signed dot products.
    static __m256i unpack(const BlockMXFP4& block) noexcept {
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.qs.data()));
        const auto halves = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
        const auto indices = _mm256_and_si256(halves, _mm256_set1_epi8(15));
        const auto lut = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
        return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut), indices);
    }

    static __m256i load(const BlockQ8_32& a) noexcept {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs.data()));
    }

    static std::int32_t correct(__m256i partial, const BlockQ8_32& a) noexcept {
        return horizontal_sum(partial) - 12 * a.sum;
    }
};

}  // namespace mxfp4::detail
