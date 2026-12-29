// SPDX-License-Identifier: MIT
#pragma once

#include "detail.h"
#include <immintrin.h>

// Internal linkage keeps each ISA local to its translation unit.
namespace q8k::detail {
namespace {

inline __m128i fold(__m256i v) noexcept {
    return _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}

inline int horizontal_sum(__m256i v) noexcept {
    __m128i s = fold(v);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

#if defined(Q8K_DPBUSD)
constexpr int width = 32;

inline __m256i load_input(const std::int8_t* x) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
}

inline __m256i load_weight(const std::int8_t* w) noexcept {
    return _mm256_xor_si256(load_input(w), _mm256_set1_epi8(-128));
}

inline __m256i accumulate(__m256i sum, __m256i w, __m256i x) noexcept {
    return Q8K_DPBUSD(sum, w, x);
}

// VPDPBUSD sees (w + 128) * x. Remove 128 * sum(x) once per input block.
inline int correction(const BlockQ8K& x) noexcept {
    const __m256i sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.bsums));
    return horizontal_sum(_mm256_madd_epi16(sums, _mm256_set1_epi16(128)));
}
#else
constexpr int width = 16;

inline __m256i load_input(const std::int8_t* x) noexcept {
    return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x)));
}

inline __m256i load_weight(const std::int8_t* w) noexcept {
    return load_input(w);
}

// Sign-extend before multiplying. Even two (-128)*(-128) products sum exactly.
inline __m256i accumulate(__m256i sum, __m256i w, __m256i x) noexcept {
    return _mm256_add_epi32(sum, _mm256_madd_epi16(w, x));
}

inline int correction(const BlockQ8K&) noexcept { return 0; }
#endif

inline std::int32_t integer(const BlockQ8K& w, const BlockQ8K& x) noexcept {
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (int j = 0; j < 256; j += 4 * width) {
        a = accumulate(a, load_weight(w.qs + j), load_input(x.qs + j));
        b = accumulate(b, load_weight(w.qs + j + width), load_input(x.qs + j + width));
        c = accumulate(c, load_weight(w.qs + j + 2 * width), load_input(x.qs + j + 2 * width));
        d = accumulate(d, load_weight(w.qs + j + 3 * width), load_input(x.qs + j + 3 * width));
    }
    return horizontal_sum(_mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d)))
           - correction(x);
}

float dot(const BlockQ8K* w, const BlockQ8K* x, std::size_t blocks) noexcept {
    float sum = 0;
    for (std::size_t k = 0; k < blocks; ++k)
        sum += static_cast<float>(integer(w[k], x[k])) * (w[k].d * x[k].d);
    return sum;
}

struct FourRows {
    __m256i a, b, c, d;

    // Reduce the four independent integer dots to the four FP32 output lanes.
    __m128 scaled(__m128 scales, const BlockQ8K& x) const noexcept {
        const __m256i ab = _mm256_hadd_epi32(a, b);
        const __m256i cd = _mm256_hadd_epi32(c, d);
        const __m128i dots = _mm_sub_epi32(fold(_mm256_hadd_epi32(ab, cd)),
                                           _mm_set1_epi32(correction(x)));
        return _mm_mul_ps(_mm_cvtepi32_ps(dots), _mm_mul_ps(scales, _mm_set1_ps(x.d)));
    }
};

// A 4 x M tile visits all M inputs while the same four weight blocks are hot.
// Strip-mine M in pairs to fit eight integer accumulators in 16 YMM registers.
template<bool Pair>
inline void panel(const BlockQ8K& w0, const BlockQ8K& w1,
                  const BlockQ8K& w2, const BlockQ8K& w3, __m128 scales,
                  const BlockQ8K& x0, const BlockQ8K* x1, __m128* y) noexcept {
    FourRows p{}, q{};
    for (int j = 0; j < 256; j += width) {
        const __m256i u = load_input(x0.qs + j);
        __m256i v{};
        if constexpr (Pair) v = load_input(x1->qs + j);
        const auto step = [&](__m256i& s, __m256i& t, const BlockQ8K& row) {
            const __m256i w = load_weight(row.qs + j);
            s = accumulate(s, w, u);
            if constexpr (Pair) t = accumulate(t, w, v);
        };
        step(p.a, q.a, w0);
        step(p.b, q.b, w1);
        step(p.c, q.c, w2);
        step(p.d, q.d, w3);
    }
    y[0] = _mm_add_ps(y[0], p.scaled(scales, x0));
    if constexpr (Pair) y[1] = _mm_add_ps(y[1], q.scaled(scales, *x1));
}

template<bool Gemv>
void tiled(MatrixViewQ8K weights, MatrixViewQ8K inputs, float* out, std::size_t stride) noexcept {
    const std::size_t batch = Gemv ? 1 : inputs.rows;
    const std::size_t blocks = weights.cols / QK_K;
    std::size_t n = 0;
    for (; n + 4 <= weights.rows; n += 4) {
        const auto* w0 = weights.row(n);
        const auto* w1 = weights.row(n + 1);
        const auto* w2 = weights.row(n + 2);
        const auto* w3 = weights.row(n + 3);
        __m128 sums[Gemv ? 1 : 16]{};
        for (std::size_t k = 0; k < blocks; ++k) {
            const __m128 scales = _mm_setr_ps(w0[k].d, w1[k].d, w2[k].d, w3[k].d);
            std::size_t m = 0;
            for (; m + 2 <= batch; m += 2)
                panel<true>(w0[k], w1[k], w2[k], w3[k], scales,
                            inputs.row(m)[k], inputs.row(m + 1) + k, sums + m);
            if (m < batch)
                panel<false>(w0[k], w1[k], w2[k], w3[k], scales,
                             inputs.row(m)[k], nullptr, sums + m);
        }
        for (std::size_t m = 0; m < batch; ++m)
            _mm_storeu_ps(out + m * stride + n, sums[m]);
    }
    for (; n < weights.rows; ++n)
        for (std::size_t m = 0; m < batch; ++m)
            out[m * stride + n] = dot(weights.row(n), inputs.row(m), blocks);
}

void gemm(MatrixViewQ8K weights, MatrixViewQ8K inputs, float* out, std::size_t stride) noexcept {
    if (inputs.rows == 1) tiled<true>(weights, inputs, out, stride);
    else tiled<false>(weights, inputs, out, stride);
}

} // namespace
} // namespace q8k::detail
