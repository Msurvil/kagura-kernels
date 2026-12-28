// SPDX-License-Identifier: MIT
// Compiled in separate AVX2 and AVX-VNNI translation units.
#include "detail.hpp"

#include <immintrin.h>

namespace q6k::detail {
namespace {

inline __m256i load32(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

inline int reduce(__m256i v) noexcept {
    auto a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_add_epi32(a, _mm_srli_si128(a, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_srli_si128(a, 4)));
}

// One 128-bit lane per group of 16 weights. Broadcast the corresponding
// signed scale from the duplicated eight-element half of the scale array.
template<int Plane>
inline __m256i broadcast_scales(__m256i scales) noexcept {
#ifdef Q6K_USE_VNNI
    constexpr int mask = 0x01010100 + Plane * 0x04040404;
    const auto indices = _mm256_set_m128i(_mm_set1_epi32(mask + 0x02020202),
                                          _mm_set1_epi32(mask));
#else
    constexpr int mask = 0x0100 + Plane * 0x0404;
    const auto indices = _mm256_set_m128i(_mm_set1_epi16(mask + 0x0202),
                                          _mm_set1_epi16(mask));
#endif
    return _mm256_shuffle_epi8(scales, indices);
}

template<int Plane, std::size_t M>
inline void accumulate(__m256i (&acc)[M], __m256i lo, __m256i hi, __m256i scales,
                       const BlockQ8K* x, std::size_t blocks, std::size_t half) noexcept {
    if constexpr (Plane >= 2) lo = _mm256_srli_epi16(lo, 4);
    lo = _mm256_and_si256(lo, _mm256_set1_epi8(15));
    hi = _mm256_and_si256(_mm256_srli_epi16(hi, 2 * Plane), _mm256_set1_epi8(3));
    const auto u = _mm256_or_si256(lo, _mm256_slli_epi16(hi, 4));
    const auto scale = broadcast_scales<Plane>(scales);
    for (std::size_t t = 0; t < M; ++t) {
        const auto a = load32(x[t * blocks].qs + half * 128 + Plane * 32);
#ifdef Q6K_USE_VNNI
        const auto dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, a);
        const auto weighted = _mm256_mullo_epi32(dot, scale);
#else
        // Two products sum to at most 2 * 63 * 128, so maddubs cannot saturate.
        const auto pairs = _mm256_maddubs_epi16(u, a);
        const auto weighted = _mm256_madd_epi16(pairs, scale);
#endif
        acc[t] = _mm256_add_epi32(acc[t], weighted);
    }
}

template<std::size_t M>
inline void dot_block(const std::byte* w, const BlockQ8K* x, std::size_t blocks,
                      float (&sums)[M]) noexcept {
    const auto scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(
        reinterpret_cast<const __m128i*>(w + offsetof(BlockQ6K, scales))));
    // The unsigned six-bit code u represents u - 32. Apply that correction
    // once per block using the signed activation sums, before the byte dots.
    __m256i acc[M];
    for (std::size_t t = 0; t < M; ++t) {
        const auto bias = _mm256_madd_epi16(scales, load32(x[t * blocks].bsums));
        acc[t] = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(bias, 5));
    }
    for (std::size_t half = 0; half < 2; ++half) {
        const auto s = half == 0 ? _mm256_permute2x128_si256(scales, scales, 0x00)
                                 : _mm256_permute2x128_si256(scales, scales, 0x11);
        const auto a = load32(w + half * 64);
        const auto b = load32(w + half * 64 + 32);
        const auto h = load32(w + offsetof(BlockQ6K, qh) + half * 32);
        accumulate<0>(acc, a, h, s, x, blocks, half);
        accumulate<1>(acc, b, h, s, x, blocks, half);
        accumulate<2>(acc, a, h, s, x, blocks, half);
        accumulate<3>(acc, b, h, s, x, blocks, half);
    }
    const float d = block_scale(w);
    for (std::size_t t = 0; t < M; ++t) {
        sums[t] += static_cast<float>(reduce(acc[t])) * (d * x[t * blocks].d);
    }
}

template<std::size_t M>
void project(const std::byte* weights, std::size_t stride, const BlockQ8K* x,
             std::size_t blocks, std::size_t n, float* output, std::size_t pitch) noexcept {
    for (std::size_t r = 0; r < n; ++r) {
        float sums[M]{};
        const auto* row = weights + r * stride;
        for (std::size_t b = 0; b < blocks; ++b) {
            dot_block(row + b * sizeof(BlockQ6K), x + b, blocks, sums);
        }
        for (std::size_t t = 0; t < M; ++t) output[t * pitch + r] = sums[t];
    }
}

}  // namespace

#ifdef Q6K_USE_VNNI
void avx_vnni(
#else
void avx2(
#endif
    const std::byte* weights, std::size_t stride, const BlockQ8K* x, std::size_t blocks,
    std::size_t m, std::size_t n, float* output, std::size_t pitch) noexcept {
    static_assert(max_m == 8);
    static constexpr decltype(&project<1>) kernels[] = {
        project<1>, project<2>, project<3>, project<4>,
        project<5>, project<6>, project<7>, project<8>};
    kernels[m - 1](weights, stride, x, blocks, n, output, pitch);
}

}  // namespace q6k::detail
