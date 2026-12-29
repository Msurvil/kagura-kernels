// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

#include <immintrin.h>

namespace q2k::detail {
namespace {

inline __m256i load256(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

inline int horizontal_sum(__m256i v) noexcept {
    auto s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

// Each 128-bit lane serves one group of 16 weights. Make four 4-byte
// lookup tables per lane, with entries {0, s, 2s, 3s} for scale s <= 15.
inline __m256i scale_tables(__m128i scales) noexcept {
    const auto indices = _mm256_setr_epi8(
        0,-1,-1,-1, 2,-1,-1,-1, 4,-1,-1,-1, 6,-1,-1,-1,
        1,-1,-1,-1, 3,-1,-1,-1, 5,-1,-1,-1, 7,-1,-1,-1);
    const auto s = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(scales), indices);
    return _mm256_mullo_epi32(s, _mm256_set1_epi32(0x03020100));
}

template<int Plane>
inline __m256i unpack(__m256i packed, __m256i tables) noexcept {
    const auto codes = _mm256_and_si256(_mm256_srli_epi16(packed, Plane * 2),
                                        _mm256_set1_epi8(3));
    const auto table = _mm256_shuffle_epi32(tables, _MM_SHUFFLE(Plane, Plane, Plane, Plane));
    return _mm256_shuffle_epi8(table, codes);
}

inline __m256i accumulate_pair(__m256i acc, __m256i w0, __m256i w1,
                               const std::int8_t* a) noexcept {
#if defined(Q2K_USE_AVXVNNI)
    acc = _mm256_dpbusd_avx_epi32(acc, w0, load256(a));
    return _mm256_dpbusd_avx_epi32(acc, w1, load256(a + 32));
#else
    // Four products fit even for -128 activations (4 * 45 * 128 = 23040).
    const auto p0 = _mm256_maddubs_epi16(w0, load256(a));
    const auto p1 = _mm256_maddubs_epi16(w1, load256(a + 32));
    const auto pair = _mm256_add_epi16(p0, p1);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(pair, _mm256_set1_epi16(1)));
#endif
}

template<int Plane, std::size_t M>
inline void add_planes(__m256i (&acc)[M], __m256i packed, __m256i tables,
                       const BlockQ8K* x, std::size_t stride, std::size_t base) noexcept {
    const auto w0 = unpack<Plane>(packed, tables);
    const auto w1 = unpack<Plane + 1>(packed, tables);
    for (std::size_t t = 0; t < M; ++t) {
        const auto* a = x[t * stride].qs + base + Plane * 32;
        acc[t] = accumulate_pair(acc[t], w0, w1, a);
    }
}

template<std::size_t M>
void multiply(const MatrixView& w, const BlockQ8K* x, float* y) noexcept {
    const auto stride = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.row_stride_bytes;
        float sums[M]{};
        for (std::size_t k = 0; k < stride; ++k) {
            const auto* b = row + k * sizeof(BlockQ2K);
            const auto sm = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
            const auto scales = _mm_and_si128(sm, _mm_set1_epi8(15));
            __m256i acc[M]{};
            for (std::size_t half = 0; half < 2; ++half) {
                const auto packed = load256(b + offsetof(BlockQ2K, qs) + half * 32);
                const auto tables = scale_tables(half ? _mm_srli_si128(scales, 8) : scales);
                add_planes<0>(acc, packed, tables, x + k, stride, half * 128);
                add_planes<2>(acc, packed, tables, x + k, stride, half * 128);
            }

            const auto mins = _mm256_srli_epi16(_mm256_cvtepu8_epi16(sm), 4);
            const float d = load_half(b + offsetof(BlockQ2K, d));
            const float dm = load_half(b + offsetof(BlockQ2K, dmin));
            for (std::size_t t = 0; t < M; ++t) {
                const auto& a = x[t * stride + k];
                const auto off = _mm256_madd_epi16(mins, load256(a.sums));
                sums[t] += contribution(d, dm, horizontal_sum(acc[t]), horizontal_sum(off), a.d);
            }
        }
        for (std::size_t t = 0; t < M; ++t) y[t * w.rows + r] = sums[t];
    }
}

inline void simd(const MatrixView& w, const BlockQ8K* x, std::size_t m, float* y) noexcept {
    using Batch = void (*)(const MatrixView&, const BlockQ8K*, float*) noexcept;
    static constexpr Batch batches[] = {multiply<1>, multiply<2>, multiply<3>, multiply<4>,
                                        multiply<5>, multiply<6>, multiply<7>, multiply<8>};
    batches[m - 1](w, x, y);
}

}  // namespace
}  // namespace q2k::detail
