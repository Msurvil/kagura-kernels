// SPDX-License-Identifier: MIT
#pragma once

#include "detail.hpp"

#include <algorithm>
#include <immintrin.h>

namespace q80::detail {

bool quantize_avx2(const float*, std::size_t, BlockQ8_0*) noexcept;

// Give each translation unit its own specialization of the inner loops.
namespace {

inline __m256i load(const BlockQ8_0& block) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block.qs));
}

inline bool has_min(__m256i x) noexcept {
    return _mm256_movemask_epi8(_mm256_cmpeq_epi8(x, _mm256_set1_epi8(-128))) != 0;
}

// Eight sums of four products. The unsigned operand is at most 128, so
// even the worst pair (-32768 or +32512) fits in a signed 16-bit lane.
inline __m256i groups(__m256i u, __m256i s) noexcept {
#if defined(Q80_USE_VNNI)
#if defined(_MSC_VER)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#endif
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}

template<bool full_range>
inline __m256i products(__m256i w, __m256i x) noexcept {
    if constexpr (full_range) {
        // -(-128) cannot be represented in a signed byte. Split w into a
        // positive low part minus its sign bit, subtracting after widening.
        const auto high = _mm256_set1_epi8(-128);
        return _mm256_sub_epi32(groups(_mm256_andnot_si256(high, w), x),
                                groups(_mm256_and_si256(high, w), x));
    }
    return groups(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
}

inline __m256i checked_products(__m256i w, __m256i x) noexcept {
    return has_min(x) ? products<true>(w, x) : products<false>(w, x);
}

inline float horizontal_sum(__m256 v) noexcept {
    const auto a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const auto b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 0x55)));
}

std::int32_t integer_dot(const BlockQ8_0& w, const BlockQ8_0& x) noexcept {
    const auto p = checked_products(load(w), load(x));
    const auto a = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    const auto b = _mm_add_epi32(a, _mm_srli_si128(a, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_srli_si128(b, 4)));
}

inline __m256 accumulate(__m256 sum, __m256i p, float scale) noexcept {
    return _mm256_add_ps(sum, _mm256_mul_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(scale)));
}

float dot(const BlockQ8_0* w, const BlockQ8_0* x, std::size_t blocks) noexcept {
    auto sum = _mm256_setzero_ps();
    for (std::size_t k = 0; k < blocks; ++k) {
        const auto p = checked_products(load(w[k]), load(x[k]));
        sum = accumulate(sum, p, expand(w[k].d) * expand(x[k].d));
    }
    return horizontal_sum(sum);
}

struct Sums {
    __m256 row[4];
};

// Four rows by one or two batch columns fit in the 16 architectural YMM
// registers. Each weight load and absolute value feeds both columns.
template<bool pair, bool full_range>
inline void panel(const BlockQ8_0* w, std::size_t ws, const BlockQ8_0* x, std::size_t xs,
                  Sums* sums, std::size_t count) noexcept {
    Sums a = sums[0], b{};
    if constexpr (pair) b = sums[1];
    for (std::size_t k = 0; k < count; ++k) {
        const auto x0 = load(x[k]);
        const float dx0 = expand(x[k].d);
        __m256i x1{};
        float dx1{};
        if constexpr (pair) {
            x1 = load(x[xs + k]);
            dx1 = expand(x[xs + k].d);
        }
        for (std::size_t r = 0; r < 4; ++r) {
            const auto& block = w[r * ws + k];
            const auto v = load(block);
            const float dw = expand(block.d);
            a.row[r] = accumulate(a.row[r], products<full_range>(v, x0), dw * dx0);
            if constexpr (pair)
                b.row[r] = accumulate(b.row[r], products<full_range>(v, x1), dw * dx1);
        }
    }
    sums[0] = a;
    if constexpr (pair) sums[1] = b;
}

template<bool full_range>
void tiled(MatrixViewQ8_0 w, MatrixViewQ8_0 x, float* y, std::size_t ys) noexcept {
    const std::size_t blocks = w.cols / QK8_0;
    // With many columns, revisit a small panel of weights while it is hot.
    // Keep all eight lanes across panels and reduce once per output.
    const std::size_t step = x.rows <= 2 ? blocks : 64;
    std::size_t r = 0;
    for (; r + 4 <= w.rows; r += 4) {
        Sums sums[16];
        std::fill_n(sums, x.rows, Sums{});
        for (std::size_t k = 0; k < blocks; k += step) {
            const std::size_t count = std::min(step, blocks - k);
            const auto* weights = w.data + r * w.stride + k;
            std::size_t m = 0;
            for (; m + 2 <= x.rows; m += 2)
                panel<true, full_range>(weights, w.stride, x.data + m * x.stride + k,
                                        x.stride, sums + m, count);
            if (m < x.rows)
                panel<false, full_range>(weights, w.stride, x.data + m * x.stride + k,
                                         x.stride, sums + m, count);
        }
        for (std::size_t m = 0; m < x.rows; ++m)
            for (std::size_t i = 0; i < 4; ++i)
                y[m * ys + r + i] = horizontal_sum(sums[m].row[i]);
    }
    for (; r < w.rows; ++r)
        for (std::size_t m = 0; m < x.rows; ++m)
            y[m * ys + r] = dot(w.data + r * w.stride, x.data + m * x.stride, blocks);
}

void gemm(MatrixViewQ8_0 w, MatrixViewQ8_0 x, float* y, std::size_t ys) noexcept {
    // Test each activation once, outside the weight loop. Our own quantizer
    // produces [-127,127], but externally stored blocks can contain -128.
    for (std::size_t m = 0; m < x.rows; ++m)
        for (std::size_t k = 0; k < x.cols / QK8_0; ++k)
            if (has_min(load(x.data[m * x.stride + k]))) {
                tiled<true>(w, x, y, ys);
                return;
            }
    tiled<false>(w, x, y, ys);
}

}  // namespace
}  // namespace q80::detail
