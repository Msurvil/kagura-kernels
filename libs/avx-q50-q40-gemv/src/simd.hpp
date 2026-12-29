// SPDX-License-Identifier: MIT
#pragma once
#include "internal.hpp"

#include <cstring>
#include <immintrin.h>

namespace avxq::detail {
namespace {

inline __m256 broadcast_scale(std::uint16_t d) noexcept {
    return _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(d)));
}

inline __m256i nibbles(const std::uint8_t* qs) noexcept {
    const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const auto both = _mm256_inserti128_si256(_mm256_castsi128_si256(packed),
                                               _mm_srli_epi16(packed, 4), 1);
    return _mm256_and_si256(both, _mm256_set1_epi8(15));
}

inline __m256i decode(const BlockQ4_0& w) noexcept {
    return _mm256_sub_epi8(nibbles(w.qs), _mm256_set1_epi8(8));
}

inline __m256i decode(const BlockQ5_0& w) noexcept {
    // A cleared high bit represents a negative value. Fill bits 4..7 in
    // exactly those lanes, sign-extending the centered 5-bit value in place.
    int high;
    std::memcpy(&high, w.qh, sizeof high);
    const auto indices = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0);
    const auto flags = _mm256_setr_epi8(1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
                                       1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    const auto bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(high), indices);
    const auto negative = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, flags), _mm256_setzero_si256());
    return _mm256_or_si256(nibbles(w.qs), _mm256_and_si256(negative, _mm256_set1_epi8(-16)));
}

inline float reduce(__m256 v) noexcept {
    const auto halves = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const auto pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
}

// Keep a vector of partial sums in registers for each output in the tile.
// Each decoded weight vector contributes to all Batch activation vectors.
template<size_t Rows, size_t Batch, class Dot, class W>
inline void tile(const Problem<W>& p, size_t row, size_t first) noexcept {
    __m256 sums[Rows][Batch]{};
    const auto k = p.blocks_per_row;
    const W* w = p.w + row * k;
    const auto* x = p.x + first * k;
    for (size_t b = 0; b < k; ++b) {
        __m256i weights[Rows];
        __m256 dw[Rows];
        for (size_t r = 0; r < Rows; ++r) {
            const auto& wb = w[r * k + b];
            weights[r] = decode(wb);
            dw[r] = broadcast_scale(wb.d);
        }
        for (size_t m = 0; m < Batch; ++m) {
            const auto& xb = x[m * k + b];
            const auto values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
            // Transfer the activation sign to the smaller operand so -128
            // also works. abs(-128) represents the unsigned magnitude 128.
            const auto magnitude = _mm256_abs_epi8(values);
            const auto dx = broadcast_scale(xb.d);
            for (size_t r = 0; r < Rows; ++r) {
                const auto dot = Dot::apply(magnitude, _mm256_sign_epi8(weights[r], values));
                const auto scale = _mm256_mul_ps(dw[r], dx);
                sums[r][m] = _mm256_add_ps(sums[r][m],
                                            _mm256_mul_ps(scale, _mm256_cvtepi32_ps(dot)));
            }
        }
    }
    for (size_t r = 0; r < Rows; ++r) {
        for (size_t m = 0; m < Batch; ++m) {
            p.y[(first + m) * p.rows + row + r] = reduce(sums[r][m]);
        }
    }
}

// Small batches reuse activations across rows. Larger batches finish all
// tiles for a row together to keep the weight stream hot in L1.
template<class Dot, class W>
void multiply_simd(const Problem<W>& p) noexcept {
    size_t r = 0;
    if (p.batch == 1) {
        for (; r + 4 <= p.rows; r += 4) tile<4, 1, Dot>(p, r, 0);
    } else if (p.batch == 2) {
        for (; r + 2 <= p.rows; r += 2) tile<2, 2, Dot>(p, r, 0);
    } else if (p.batch == 4) {
        for (; r + 2 <= p.rows; r += 2) tile<2, 4, Dot>(p, r, 0);
    }
    // Also handles the last unpaired rows of the smaller batches.
    for (; r < p.rows; ++r) {
        size_t m = 0;
        for (; m + 8 <= p.batch; m += 8) tile<1, 8, Dot>(p, r, m);
        if (p.batch - m >= 4) {
            tile<1, 4, Dot>(p, r, m);
            m += 4;
        }
        switch (p.batch - m) {
        case 3: tile<1, 3, Dot>(p, r, m); break;
        case 2: tile<1, 2, Dot>(p, r, m); break;
        case 1: tile<1, 1, Dot>(p, r, m); break;
        default: break;
        }
    }
}

} // namespace
} // namespace avxq::detail
