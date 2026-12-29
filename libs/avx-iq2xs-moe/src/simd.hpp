#pragma once

#include "internal.hpp"

#include <immintrin.h>

namespace avx_iq2xs::detail {
namespace {

alignas(64) constexpr auto sign_vectors = [] {
    std::array<std::uint64_t, 128> signs{};
    for (std::size_t i = 0; i < signs.size(); ++i)
        for (int j = 0; j < 8; ++j)
            signs[i] |= ((ksigns[i] >> j) & 1 ? 255ULL : 1ULL) << (8 * j);
    return signs;
}();

inline __m256i decode32(const std::byte* ptr) noexcept {
    const auto a = load16(ptr);
    const auto b = load16(ptr + 2);
    const auto c = load16(ptr + 4);
    const auto d = load16(ptr + 6);
    const auto mags = _mm256_set_epi64x(iq2xs_grid[d & 511], iq2xs_grid[c & 511],
                                         iq2xs_grid[b & 511], iq2xs_grid[a & 511]);
    const auto signs = _mm256_set_epi64x(sign_vectors[d >> 9], sign_vectors[c >> 9],
                                          sign_vectors[b >> 9], sign_vectors[a >> 9]);
    // Shift signed weights to [0,86]. This preserves Q8 code -128, which
    // cannot be negated in a signed byte. Subtract 43 * bsums below.
    return _mm256_add_epi8(_mm256_sign_epi8(mags, signs), _mm256_set1_epi8(43));
}

inline __m128i scale_bytes(const std::byte* ptr) noexcept {
    const auto raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
    const auto nibbles = _mm_unpacklo_epi8(raw, _mm_srli_epi16(raw, 4));
    const auto s = _mm_and_si128(nibbles, _mm_set1_epi8(15));
    return _mm_add_epi8(_mm_add_epi8(s, s), _mm_set1_epi8(1));
}

inline int reduce(__m256i v) noexcept {
    auto s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

template<int M>
void run(const MatrixView& w, const BlockQ8K* x, float* y) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.stride_bytes;
        float sums[M]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* block = row + b * sizeof(BlockIQ2XS);
            const auto s = scale_bytes(block + offsetof(BlockIQ2XS, scales));
            const auto scales = _mm256_broadcastsi128_si256(s);
            const auto bias = _mm256_mullo_epi16(_mm256_cvtepu8_epi16(s), _mm256_set1_epi16(43));
            __m256i dots[M];
            for (int t = 0; t < M; ++t) {
                const auto* bs = x[t * blocks + b].bsums;
                const auto sums16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bs));
                dots[t] = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_madd_epi16(sums16, bias));
            }

            // One scale per 128-bit lane. PSHUFB zero-extends each byte into
            // either 16-bit (AVX2) or 32-bit (AVX-VNNI) scale factors.
#ifdef IQ2XS_USE_VNNI
            auto index = _mm256_set_m128i(_mm_set1_epi32(-255), _mm_set1_epi32(-256));
            const auto step = _mm256_set1_epi32(2);
#else
            auto index = _mm256_set_m128i(_mm_set1_epi16(-255), _mm_set1_epi16(-256));
            const auto step = _mm256_set1_epi16(2);
#endif
            for (int g = 0; g < 8; ++g) {
                const auto u = decode32(block + offsetof(BlockIQ2XS, qs) + 8 * g);
                const auto factors = _mm256_shuffle_epi8(scales, index);
                index = _mm256_add_epi8(index, step);
                for (int t = 0; t < M; ++t) {
                    const auto* q = x[t * blocks + b].qs + 32 * g;
                    const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
#ifdef IQ2XS_USE_VNNI
                    const auto dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, a);
                    const auto weighted = _mm256_mullo_epi32(dot, factors);
#else
                    // Each pair is bounded by 2 * 86 * 128 = 22016.
                    const auto pairs = _mm256_maddubs_epi16(u, a);
                    const auto weighted = _mm256_madd_epi16(pairs, factors);
#endif
                    dots[t] = _mm256_add_epi32(dots[t], weighted);
                }
            }
            const float d = half_value(load16(block)) * 0.125f;
            for (int t = 0; t < M; ++t)
                sums[t] += static_cast<float>(reduce(dots[t])) * (d * x[t * blocks + b].d);
        }
        for (int t = 0; t < M; ++t)
            y[t * w.rows + r] = sums[t];
    }
}

void run_batch(const MatrixView& w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    switch (m) {
    case 1: return run<1>(w, x, y);
    case 2: return run<2>(w, x, y);
    case 3: return run<3>(w, x, y);
    case 4: return run<4>(w, x, y);
    case 5: return run<5>(w, x, y);
    case 6: return run<6>(w, x, y);
    case 7: return run<7>(w, x, y);
    case 8: return run<8>(w, x, y);
    }
}

} // namespace
} // namespace avx_iq2xs::detail
