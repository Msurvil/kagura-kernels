// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

#include <immintrin.h>

namespace q5k::detail {
namespace {

inline __m256i bytes32(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

inline int reduce(__m256i x) noexcept {
    auto v = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4e));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xb1));
    return _mm_cvtsi128_si32(v);
}

// Reduce four independent token accumulators in parallel. Each hadd acts
// within 128-bit lanes, so only the final addition has to cross lanes.
inline __m128 reduce_four(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    const auto halves = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    return _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(halves),
                                        _mm256_extracti128_si256(halves, 1)));
}

template<std::size_t M, class PairDot>
void kernel(const MatrixView& w, const BlockQ8K* input, float* output) noexcept {
    const auto blocks = w.cols / QK_K;
    const auto low = _mm256_set1_epi8(15);
    const auto high = _mm256_set1_epi8(16);
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.row_stride_bytes;
        float sums[M]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = row + b * sizeof(BlockQ5K);
            const auto f = factors(p);
            auto plane = bytes32(p + offsetof(BlockQ5K, qh));
            __m256i dots[M]{};
            // Decode each pair of 32-weight groups once for all M tokens.
            // After each shift only the bottom two bits of each byte are read.
            for (int g = 0; g < 8; g += 2) {
                const auto packed = bytes32(p + offsetof(BlockQ5K, qs) + 16 * g);
                const auto q0 = _mm256_or_si256(_mm256_and_si256(packed, low),
                    _mm256_and_si256(_mm256_slli_epi16(plane, 4), high));
                const auto q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(packed, 4), low),
                    _mm256_and_si256(_mm256_slli_epi16(plane, 3), high));
                plane = _mm256_srli_epi16(plane, 2);
                const PairDot dot(f.scales[g], f.scales[g + 1]);
                for (std::size_t t = 0; t < M; ++t) {
                    const auto* x = input[t * blocks + b].qs + 32 * g;
                    dots[t] = _mm256_add_epi32(dots[t], dot(q0, q1, bytes32(x), bytes32(x + 32)));
                }
            }
            // Each minimum covers two consecutive 16-element activation sums.
            const auto m8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(f.mins));
            const auto mins = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m8, m8));
            const float d = half(load<std::uint16_t>(p));
            const float dm = half(load<std::uint16_t>(p + 2));
            for (std::size_t t = 0; t + 4 <= M; t += 4) {
                const auto* a = input + t * blocks + b;
                const auto offset = [&](std::size_t j) {
                    return _mm256_madd_epi16(mins, bytes32(a[j * blocks].bsums));
                };
                const auto dx = _mm_setr_ps(a[0].d, a[blocks].d, a[2 * blocks].d, a[3 * blocks].d);
                const auto weighted = reduce_four(dots[t], dots[t + 1], dots[t + 2], dots[t + 3]);
                const auto offsets = reduce_four(offset(0), offset(1), offset(2), offset(3));
                const auto pos = _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(d), dx), weighted);
                const auto neg = _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(dm), dx), offsets);
                const auto result = _mm_add_ps(_mm_loadu_ps(sums + t), _mm_sub_ps(pos, neg));
                _mm_storeu_ps(sums + t, result);
            }
            for (std::size_t t = M / 4 * 4; t < M; ++t) {
                const auto& a = input[t * blocks + b];
                const auto offsets = _mm256_madd_epi16(mins, bytes32(a.bsums));
                sums[t] += (d * a.d) * static_cast<float>(reduce(dots[t])) -
                           (dm * a.d) * static_cast<float>(reduce(offsets));
            }
        }
        for (std::size_t t = 0; t < M; ++t)
            output[t * w.rows + r] = sums[t];
    }
}

template<class PairDot>
void run_batch(const MatrixView& w, std::size_t m, const BlockQ8K* input, float* output) noexcept {
    using Run = void (*)(const MatrixView&, const BlockQ8K*, float*) noexcept;
    static constexpr Run implementations[] = {
        kernel<1, PairDot>, kernel<2, PairDot>, kernel<3, PairDot>, kernel<4, PairDot>,
        kernel<5, PairDot>, kernel<6, PairDot>, kernel<7, PairDot>, kernel<8, PairDot>
    };
    implementations[m - 1](w, input, output);
}

}  // namespace
}  // namespace q5k::detail
