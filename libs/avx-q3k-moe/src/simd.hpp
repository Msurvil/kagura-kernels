// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

#include <immintrin.h>
#include <utility>

#if defined(_MSC_VER)
#define Q3K_INLINE __forceinline
#else
#define Q3K_INLINE inline __attribute__((always_inline))
#endif

namespace q3k::detail {
namespace {

template<class T>
Q3K_INLINE T load(const void* address) noexcept {
    T v;
    std::memcpy(&v, address, sizeof(v));
    return v;
}

Q3K_INLINE __m256i unpack_scales(const std::byte* p) noexcept {
    auto packed = _mm_setzero_si128();
    std::memcpy(&packed, p, 8);
    const auto nibbles = _mm_unpacklo_epi64(packed, _mm_srli_epi16(packed, 4));
    const auto hi = _mm_srlv_epi32(_mm_set1_epi32(load<int>(p + 8)), _mm_setr_epi32(0, 2, 4, 6));
    const auto u = _mm_or_si128(_mm_and_si128(nibbles, _mm_set1_epi8(15)),
                                _mm_and_si128(_mm_slli_epi16(hi, 4), _mm_set1_epi8(48)));
    return _mm256_cvtepi8_epi16(_mm_sub_epi8(u, _mm_set1_epi8(32)));
}

// Each 128-bit lane covers 16 codes and has its own signed scale.
template<int G>
Q3K_INLINE __m256i scale_pair(__m256i scales) noexcept {
    constexpr int offset = (G % 4) * 4;
#if Q3K_USE_VNNI
    // DPBUSD produces signed dwords. Only their low signed words contribute
    // to DPWSSD, since a four-product sum fits in [-3584, 3556].
    constexpr int a = std::bit_cast<int>(0x80800000u + (offset + 1) * 256 + offset);
    constexpr int b = a + 0x0202;
#else
    constexpr int a = 0x01000100 + offset * 0x01010101;
    constexpr int b = a + 0x02020202;
#endif
    const auto mask = _mm256_set_m128i(_mm_set1_epi32(b), _mm_set1_epi32(a));
    const auto half = _mm256_permute2x128_si256(scales, scales, G < 4 ? 0x00 : 0x11);
    return _mm256_shuffle_epi8(half, mask);
}

Q3K_INLINE __m256i dot(__m256i acc, __m256i u, __m256i x, __m256i scale) noexcept {
#if Q3K_USE_VNNI
    const auto four = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, x);
    return _mm256_dpwssd_avx_epi32(acc, four, scale);
#else
    // u in [0,7] means even a pair of -128 activations cannot saturate.
    const auto two = _mm256_maddubs_epi16(u, x);
    auto result = _mm256_add_epi32(acc, _mm256_madd_epi16(two, scale));
#if defined(__GNUC__) && !defined(__clang__)
    // Keep GCC from saving every group's products to the stack before summing.
    __asm__("" : "+x"(result));
#endif
    return result;
#endif
}

template<int G, std::size_t... T>
Q3K_INLINE void group(__m256i* acc, const BlockQ8K* x, std::size_t blocks,
                      __m256i high, __m256i low, __m256i scales,
                      std::index_sequence<T...>) noexcept {
    const auto lo = _mm256_srli_epi16(low, (G % 4) * 2);
    __m256i hi;
    if constexpr (G < 2) hi = _mm256_slli_epi16(high, 2 - G);
    else hi = _mm256_srli_epi16(high, G - 2);
    const auto u = _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi8(3)),
                                   _mm256_and_si256(hi, _mm256_set1_epi8(4)));
    const auto s = scale_pair<G>(scales);
    ((acc[T] = dot(acc[T], u, load<__m256i>(x[T * blocks].qs + G * 32), s)), ...);
}

Q3K_INLINE int horizontal_sum(__m256i v) noexcept {
    auto a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4e));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xb1));
    return _mm_cvtsi128_si32(a);
}

// Reduce four token sums together, keeping the integer-to-float conversion
// and per-block scaling in SIMD registers.
Q3K_INLINE void sum_four(const __m256i* acc, const BlockQ8K* a, std::size_t blocks,
                         float d, float* sums) noexcept {
    const auto ab = _mm256_hadd_epi32(acc[0], acc[1]);
    const auto cd = _mm256_hadd_epi32(acc[2], acc[3]);
    const auto pairs = _mm256_hadd_epi32(ab, cd);
    const auto total = _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
    const auto dx = _mm_setr_ps(a[0].d, a[blocks].d, a[2 * blocks].d, a[3 * blocks].d);
    const auto term = _mm_mul_ps(_mm_cvtepi32_ps(total), _mm_mul_ps(_mm_set1_ps(d), dx));
    _mm_storeu_ps(sums, _mm_add_ps(_mm_loadu_ps(sums), term));
}

template<std::size_t M>
void run(MatrixView w, const BlockQ8K* x, float* y) noexcept {
    constexpr auto tokens = std::make_index_sequence<M>{};
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.stride_bytes;
        float sums[M]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = row + b * sizeof(BlockQ3K);
            const auto scales = unpack_scales(p + offsetof(BlockQ3K, scales));
            const auto high = load<__m256i>(p);
            const auto low0 = load<__m256i>(p + 32);
            const auto low1 = load<__m256i>(p + 64);
            const auto* a = x + b;
            __m256i acc[M];
            // Codes are unpacked as q+4. Subtract the bias once per block,
            // using the 16 sums already computed by the activation quantizer.
            for (std::size_t t = 0; t < M; ++t) {
                const auto bs = load<__m256i>(a[t * blocks].bsums);
                const auto bias = _mm256_slli_epi32(_mm256_madd_epi16(scales, bs), 2);
                acc[t] = _mm256_sub_epi32(_mm256_setzero_si256(), bias);
            }
            group<0>(acc, a, blocks, high, low0, scales, tokens);
            group<1>(acc, a, blocks, high, low0, scales, tokens);
            group<2>(acc, a, blocks, high, low0, scales, tokens);
            group<3>(acc, a, blocks, high, low0, scales, tokens);
            group<4>(acc, a, blocks, high, low1, scales, tokens);
            group<5>(acc, a, blocks, high, low1, scales, tokens);
            group<6>(acc, a, blocks, high, low1, scales, tokens);
            group<7>(acc, a, blocks, high, low1, scales, tokens);
            const float d = from_half(load<std::uint16_t>(p + offsetof(BlockQ3K, d)));
            if constexpr (M >= 4) sum_four(acc, a, blocks, d, sums);
            if constexpr (M == 8) sum_four(acc + 4, a + 4 * blocks, blocks, d, sums + 4);
            for (std::size_t t = M / 4 * 4; t < M; ++t) {
                sums[t] += static_cast<float>(horizontal_sum(acc[t])) * (d * a[t * blocks].d);
            }
        }
        for (std::size_t t = 0; t < M; ++t) y[t * w.rows + r] = sums[t];
    }
}

} // namespace

#if Q3K_USE_VNNI
void avxvnni(MatrixView w, std::size_t m, const BlockQ8K* x, float* y) noexcept {
#else
void avx2(MatrixView w, std::size_t m, const BlockQ8K* x, float* y) noexcept {
#endif
    switch (m) {
    case 1: run<1>(w, x, y); break;
    case 2: run<2>(w, x, y); break;
    case 3: run<3>(w, x, y); break;
    case 4: run<4>(w, x, y); break;
    case 5: run<5>(w, x, y); break;
    case 6: run<6>(w, x, y); break;
    case 7: run<7>(w, x, y); break;
    case 8: run<8>(w, x, y); break;
    }
}

} // namespace q3k::detail
#undef Q3K_INLINE
