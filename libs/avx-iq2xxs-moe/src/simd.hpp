// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"
#include "tables.hpp"

#include <immintrin.h>

namespace iq2xxs::detail {
// TU-local templates keep the two instruction sets separate even without inlining.
namespace {

inline __m256i lanes(std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t d) noexcept {
    return _mm256_set_epi64x(std::bit_cast<std::int64_t>(d), std::bit_cast<std::int64_t>(c),
                             std::bit_cast<std::int64_t>(b), std::bit_cast<std::int64_t>(a));
}

inline __m256i decode32(std::uint32_t indices, std::uint32_t control) noexcept {
    const auto magnitudes = lanes(grid[indices & 255], grid[(indices >> 8) & 255],
                                  grid[(indices >> 16) & 255], grid[indices >> 24]);
    const auto signs = lanes(sign_factors[control & 127], sign_factors[(control >> 7) & 127],
                             sign_factors[(control >> 14) & 127], sign_factors[(control >> 21) & 127]);
    return _mm256_sign_epi8(magnitudes, signs);
}

inline __m256i partial_dot(__m256i w, const BlockQ8& a) noexcept {
    const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
    // Move the activation sign to the weight. Even abs(-128) fits the unsigned operand.
    const auto u = _mm256_abs_epi8(x);
    const auto v = _mm256_sign_epi8(w, x);
#if defined(IQ2XXS_COMPILE_VNNI)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, v);
#else
    // Adjacent products sum to at most 2 * 128 * 43, so saturation is impossible.
    const auto pairs = _mm256_maddubs_epi16(u, v);
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
#endif
}

inline float dot32(__m256i w, const BlockQ8& a, float db) noexcept {
    const auto partial = partial_dot(w, a);
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(partial), _mm256_extracti128_si256(partial, 1));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return static_cast<float>(_mm_cvtsi128_si32(sum)) * (db * a.d);
}

// Each horizontal add stays in 128-bit halves. After two adds, each
// half holds four independent token sums for half a sub-block.
inline __m128 dot_four(__m256i w, const BlockQ8* x, std::size_t stride, float db) noexcept {
    const auto& a = x[0];
    const auto& b = x[stride];
    const auto& c = x[2 * stride];
    const auto& d = x[3 * stride];
    const auto ab = _mm256_hadd_epi32(partial_dot(w, a), partial_dot(w, b));
    const auto cd = _mm256_hadd_epi32(partial_dot(w, c), partial_dot(w, d));
    const auto halves = _mm256_hadd_epi32(ab, cd);
    const auto dots = _mm_add_epi32(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1));
    const auto scales = _mm_mul_ps(_mm_set1_ps(db), _mm_setr_ps(a.d, b.d, c.d, d.d));
    return _mm_mul_ps(_mm_cvtepi32_ps(dots), scales);
}

template<std::size_t M>
void run(MatrixView w, const BlockQ8* x, float* y) noexcept {
    constexpr auto tiles = M / 4;
    const auto stride = w.cols / Q8_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.weights.data() + r * w.stride_blocks;
        __m128 sums[2]{};
        float tail[3]{};
        for (std::size_t b = 0; b < w.cols / QK; ++b) {
            const float d = half_to_float(row[b].d);
            for (unsigned s = 0; s < 8; ++s) {
                const auto* p = row[b].qs + 4 * s;
                const auto control = word(p + 2);
                const auto weights = decode32(word(p), control);
                const auto db = subscale(d, control);
                const auto* group = x + 8 * b + s;
                for (std::size_t t = 0; t < tiles; ++t) {
                    const auto dot = dot_four(weights, group + 4 * t * stride, stride, db);
                    sums[t] = _mm_add_ps(sums[t], dot);
                }
                for (std::size_t t = 0; t < M % 4; ++t) {
                    tail[t] += dot32(weights, group[(4 * tiles + t) * stride], db);
                }
            }
        }
        for (std::size_t t = 0; t < tiles; ++t) {
            float values[4];
            _mm_storeu_ps(values, sums[t]);
            for (std::size_t j = 0; j < 4; ++j) y[(4 * t + j) * w.rows + r] = values[j];
        }
        for (std::size_t t = 0; t < M % 4; ++t) y[(4 * tiles + t) * w.rows + r] = tail[t];
    }
}

void simd_gemv(MatrixView w, const BlockQ8* x, float* y, std::size_t m) noexcept {
    using Batch = void (*)(MatrixView, const BlockQ8*, float*) noexcept;
    static constexpr Batch kernels[]{run<1>, run<2>, run<3>, run<4>, run<5>, run<6>, run<7>, run<8>};
    kernels[m - 1](w, x, y);
}

} // namespace
} // namespace iq2xxs::detail
