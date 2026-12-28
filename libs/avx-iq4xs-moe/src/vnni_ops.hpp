// SPDX-License-Identifier: MIT
#pragma once
#include "simd.hpp"

namespace iq4xs::detail {
namespace {
template<auto DotBytes>
struct VnniOps {
    static __m256i table(__m256i lut) noexcept {
        return _mm256_xor_si256(lut, _mm256_set1_epi8(-128));
    }
    static __m256i factor(int scale) noexcept { return _mm256_set1_epi32(scale); }
    static __m256i dot(__m256i w, __m256i a, __m256i ls) noexcept {
        const auto groups = DotBytes(w, a);
        return _mm256_mullo_epi32(groups, ls);
    }
    static __m256i correct(__m256i sum, __m256i scales, const BlockQ8K& a) noexcept {
        // The unsigned LUT adds 128 per weight. Remove the total bias once
        // per block. Only the horizontal sum of the corrected lanes matters.
        __m256i halves;
        std::memcpy(&halves, a.bsums, sizeof halves);
        const auto totals = _mm256_madd_epi16(halves, _mm256_set1_epi16(1));
        const auto bias = _mm256_mullo_epi32(totals, scales);
        return _mm256_sub_epi32(sum, _mm256_slli_epi32(bias, 7));
    }
};
} // namespace
} // namespace iq4xs::detail
