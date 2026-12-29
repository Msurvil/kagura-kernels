// SPDX-License-Identifier: MIT
#pragma once

#include "detail.hpp"

#include <immintrin.h>
#include <utility>

namespace iq4nl::detail {
namespace {

inline __m256i unpack(const BlockIQ4NL& block) noexcept {
    const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.qs));
    const auto halves = _mm256_inserti128_si256(
        _mm256_castsi128_si256(packed), _mm_srli_epi16(packed, 4), 1);
    const auto indices = _mm256_and_si256(halves, _mm256_set1_epi8(15));
    const auto table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table), indices);
}

inline float horizontal_sum(__m256 x) noexcept {
    const auto four = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    const auto two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, _MM_SHUFFLE(1, 1, 1, 1))));
}

template<class Dot>
inline __m256 accumulate(__m256 sum, __m256i weights, float d, const BlockQ8_0& x) noexcept {
    const auto values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.qs));
    // Move the sign onto the LUT values, which never include -128. This also
    // handles externally encoded Q8_0 blocks with -128 as an unsigned magnitude.
    const auto dots = Dot::apply(_mm256_abs_epi8(values), _mm256_sign_epi8(weights, values));
    const auto scales = _mm256_set1_ps(d);
    return _mm256_add_ps(sum, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
}

// Reuse the activation scales across all rows. Bound the stack buffer to
// 4 KiB and convert in the kernel for unusually wide matrices.
template<class Dot, std::size_t... I>
void tile(MatrixViewIQ4NL w, const BlockQ8_0* x, float* y,
          std::index_sequence<I...>) noexcept {
    constexpr std::size_t width = sizeof...(I);
    constexpr std::size_t capacity = 1024 / width;
    const std::size_t stride = w.cols / QK;
    float scales[capacity][width];
    if (stride <= capacity) {
        for (std::size_t b = 0; b < stride; ++b) {
            ((scales[b][I] = scale(x[I * stride + b].d)), ...);
        }
    }
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.blocks.data() + r * stride;
        __m256 sums[width]{};
        for (std::size_t b = 0; b < stride; ++b) {
            const auto weights = unpack(row[b]);
            const float d = scale(row[b].d);
            auto update = [&](std::size_t i) {
                const auto& input = x[i * stride + b];
                const float dx = stride <= capacity ? scales[b][i] : scale(input.d);
                sums[i] = accumulate<Dot>(sums[i], weights, d * dx, input);
            };
            (update(I), ...);
        }
        ((y[I * w.rows + r] = horizontal_sum(sums[I])), ...);
    }
}

template<class Dot>
void simd(MatrixViewIQ4NL w, const BlockQ8_0* x, std::size_t m, float* y) noexcept {
    const std::size_t stride = w.cols / QK;
    std::size_t a = 0;
    for (; a + 4 <= m; a += 4) {
        tile<Dot>(w, x + a * stride, y + a * w.rows, std::make_index_sequence<4>{});
    }
    if (m & 2) {
        tile<Dot>(w, x + a * stride, y + a * w.rows, std::make_index_sequence<2>{});
        a += 2;
    }
    if (m & 1) {
        tile<Dot>(w, x + a * stride, y + a * w.rows, std::make_index_sequence<1>{});
    }
}

} // namespace
} // namespace iq4nl::detail
