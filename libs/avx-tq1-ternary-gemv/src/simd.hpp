// SPDX-License-Identifier: MIT
#pragma once

#include "kernel.hpp"

#include <cstring>
#include <immintrin.h>

namespace tq1::detail {
namespace {
namespace simd {

struct Decoded { __m256i lanes[8]; };
struct Planes { __m256i t0, t1, t2, t3, t4; };

// Extract one balanced trit given two successive base-3 quotients.
inline __m256i digit(__m256i q, __m256i next) noexcept {
    return _mm256_sub_epi16(_mm256_sub_epi16(q, _mm256_mullo_epi16(next, _mm256_set1_epi16(3))),
                            _mm256_set1_epi16(1));
}

inline Planes expand(__m256i q) noexcept {
    // Exact floors on [0,242]. For d = 3,9,27 the reciprocal numerator
    // times d is 513, and for 81 it is 16384+59. The errors are < 1/d.
    const auto q1 = _mm256_srli_epi16(_mm256_mullo_epi16(q, _mm256_set1_epi16(171)), 9);
    const auto q2 = _mm256_srli_epi16(_mm256_mullo_epi16(q, _mm256_set1_epi16(57)), 9);
    const auto q3 = _mm256_srli_epi16(_mm256_mullo_epi16(q, _mm256_set1_epi16(19)), 9);
    const auto q4 = _mm256_srli_epi16(_mm256_mullo_epi16(q, _mm256_set1_epi16(203)), 14);
    return {digit(q, q1), digit(q1, q2), digit(q2, q3), digit(q3, q4),
            _mm256_sub_epi16(q4, _mm256_set1_epi16(1))};
}

inline __m256i join_planes(__m256i a, __m256i b) noexcept {
    // VPACKSSWB interleaves the halves of two consecutive 16-lane planes.
    return _mm256_permute4x64_epi64(_mm256_packs_epi16(a, b), 0xd8);
}

inline __m128i narrow(__m256i v) noexcept {
    return _mm_packs_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}

inline __m128i tail(const std::uint8_t* src) noexcept {
    // Replicate the final four codes (0..80) and obtain all four quotients
    // in parallel. Only the last four payload bytes are read.
    int codes;
    std::memcpy(&codes, src, sizeof(codes));
    const auto v = _mm256_cvtepu8_epi16(_mm_set1_epi32(codes));
    const auto factors = _mm256_setr_epi16(512,512,512,512,171,171,171,171,
                                            57,57,57,57,19,19,19,19);
    const auto q = narrow(_mm256_srli_epi16(_mm256_mullo_epi16(v, factors), 9));
    const auto next = _mm_srli_si128(q, 4);
    const auto three = _mm_add_epi8(next, _mm_add_epi8(next, next));
    return _mm_sub_epi8(_mm_sub_epi8(q, three), _mm_set1_epi8(1));
}

inline Decoded decode(const BlockTQ1& block) noexcept {
    const auto* p = block.qs;
    const auto codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const auto lo = expand(_mm256_unpacklo_epi8(codes, _mm256_setzero_si256()));
    const auto hi = expand(_mm256_unpackhi_epi8(codes, _mm256_setzero_si256()));
    const auto last = expand(_mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32))));
    return {{_mm256_packs_epi16(lo.t0, hi.t0), _mm256_packs_epi16(lo.t1, hi.t1),
             _mm256_packs_epi16(lo.t2, hi.t2), _mm256_packs_epi16(lo.t3, hi.t3),
             _mm256_packs_epi16(lo.t4, hi.t4), join_planes(last.t0, last.t1),
             join_planes(last.t2, last.t3), _mm256_set_m128i(tail(p + 48), narrow(last.t4))}};
}

inline __m256i load(const std::int8_t* x) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
}

inline int reduce(__m256i v) noexcept {
    auto s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

}  // namespace simd
}  // namespace
}  // namespace tq1::detail
