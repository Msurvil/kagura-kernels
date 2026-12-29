// SPDX-License-Identifier: MIT
#pragma once

#include "tiles.hpp"
#include <immintrin.h>

namespace mxfp4::detail {
namespace {

// Duplicate 16 bytes into both lanes. Extract low nibbles below the lane
// boundary and high nibbles above it, matching quantize_block's permutation.
inline __m256i decode(const Block& block) noexcept {
    const auto packed = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.data)));
    const auto indices = _mm256_and_si256(
        _mm256_blend_epi32(packed, _mm256_srli_epi16(packed, 4), 0xf0),
        _mm256_set1_epi8(15));
    const auto lut = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    return _mm256_shuffle_epi8(lut, indices);
}

inline __m256 scale(const Block& block) noexcept {
    return _mm256_set1_ps(0.5f * e8m0(block.exponent));
}

inline float reduce(__m256 value) noexcept {
    auto sum = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    return _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55)));
}

template<class Ops>
struct Simd {
    struct Pair {
        __m256i first, second;
        __m256 scales;

        Pair(const Block& a, const Block& b) noexcept
            : first(decode(a)), second(decode(b)),
              scales(_mm256_blend_ps(scale(a), scale(b), 0xcc)) {}

        // Pack two rows as [a0 a1 b0 b1 | a2 a3 b2 b3]. Transfer the
        // activation sign to each weight so abs(q) is reused as unsigned.
        inline __m256 update(__m256 acc, const Q8& x) const noexcept {
            const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.lanes));
            const auto dot = Ops::pair(_mm256_abs_epi8(q), _mm256_sign_epi8(first, q),
                                      _mm256_sign_epi8(second, q));
            const auto factor = _mm256_mul_ps(scales, _mm256_set1_ps(x.scale));
            return _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), factor, acc);
        }
    };

    static inline void finish(__m256 acc, float& a, float& b) noexcept {
        auto v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        v = _mm_add_ps(v, _mm_shuffle_ps(v, v, 0xb1));
        a = _mm_cvtss_f32(v);
        b = _mm_cvtss_f32(_mm_movehl_ps(v, v));
    }

    // Five packed accumulators leave room for the LUT, masks, decoded rows,
    // scales and dot products in the 16 architectural YMM registers.
    static void five(const Block* w, const Q8* q, std::size_t n, Result<2, 5>& out) noexcept {
        const auto zero = _mm256_setzero_ps();
        __m256 t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        for (std::size_t k = 0; k < n; ++k, q += 5) {
            const Pair rows(w[k], w[n + k]);
            t0 = rows.update(t0, q[0]);
            t1 = rows.update(t1, q[1]);
            t2 = rows.update(t2, q[2]);
            t3 = rows.update(t3, q[3]);
            t4 = rows.update(t4, q[4]);
        }
        finish(t0, out.values[0][0], out.values[1][0]);
        finish(t1, out.values[0][1], out.values[1][1]);
        finish(t2, out.values[0][2], out.values[1][2]);
        finish(t3, out.values[0][3], out.values[1][3]);
        finish(t4, out.values[0][4], out.values[1][4]);
    }

    template<int R, int M>
    static void compute(const Block* w, const Q8* q, std::size_t n, Result<R, M>& out) noexcept {
        if constexpr (R == 2 && M == 5) {
            five(w, q, n, out);
        } else if constexpr (R == 2) {
            __m256 acc[M]{};
            for (std::size_t k = 0; k < n; ++k, q += M) {
                const Pair rows(w[k], w[n + k]);
                for (int m = 0; m < M; ++m) acc[m] = rows.update(acc[m], q[m]);
            }
            for (int m = 0; m < M; ++m)
                finish(acc[m], out.values[0][m], out.values[1][m]);
        } else {
            __m256 acc[M]{};
            for (std::size_t k = 0; k < n; ++k, q += M) {
                const auto weight = decode(w[k]);
                const auto ws = scale(w[k]);
                for (int m = 0; m < M; ++m) {
                    const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q[m].lanes));
                    const auto dot = Ops::dot(_mm256_abs_epi8(x), _mm256_sign_epi8(weight, x));
                    const auto factor = _mm256_mul_ps(ws, _mm256_set1_ps(q[m].scale));
                    acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), factor, acc[m]);
                }
            }
            for (int m = 0; m < M; ++m) out.values[0][m] = reduce(acc[m]);
        }
    }
};

} // namespace
} // namespace mxfp4::detail
