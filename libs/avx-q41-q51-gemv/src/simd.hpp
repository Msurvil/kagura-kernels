// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <immintrin.h>

namespace qgemv::detail {
// Local linkage keeps the AVX2 and VNNI instantiations separate even in debug builds.
namespace {

inline int load32(const void* p) noexcept {
    int bits;
    std::memcpy(&bits, p, sizeof(bits));
    return bits;
}

template<class Weight>
inline __m256i unpack(const Weight& w) noexcept {
    const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.qs));
    const auto nibbles = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
    auto q = _mm256_and_si256(nibbles, _mm256_set1_epi8(15));
    if constexpr (std::is_same_v<Weight, BlockQ5_1>) {
        // Expand each little-endian bitmap byte to eight copies, then test
        // a different bit in each lane. Both halves use the same bit order.
        const auto bytes = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                             0x0101010101010101LL, 0);
        const auto bits = _mm256_set1_epi64x(std::bit_cast<long long>(0x8040201008040201ULL));
        const auto high = _mm256_shuffle_epi8(_mm256_set1_epi32(load32(w.qh)), bytes);
        const auto clear = _mm256_cmpeq_epi8(_mm256_and_si256(high, bits), _mm256_setzero_si256());
        q = _mm256_or_si256(q, _mm256_andnot_si256(clear, _mm256_set1_epi8(16)));
    }
    return q;
}

inline __m256i load_codes(const BlockQ8_1& a) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
}

inline __m256i dot4(__m256i w, __m256i x) noexcept {
#if defined(QGEMV_USE_VNNI)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, x);
#else
    // Adjacent pairs have magnitude <= 2 * 31 * 128, so maddubs never saturates.
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));
#endif
}

inline __m128i fold_halves(__m256i v) noexcept {
    return _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}

// Four independent 32-element dot products. Finish the reduction in integer
// arithmetic so the asymmetric correction can be applied once per block.
inline __m128 reduce_four(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    const auto ab = _mm256_hadd_epi32(a, b);
    const auto cd = _mm256_hadd_epi32(c, d);
    return _mm_cvtepi32_ps(fold_halves(_mm256_hadd_epi32(ab, cd)));
}

struct Stats {
    __m128 d, offset;
};

inline Stats split_pairs(__m128 lo, __m128 hi) noexcept {
    return {_mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0)),
            _mm_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1))};
}

inline __m128 pair_stats(const BlockQ8_1& a, const BlockQ8_1& b) noexcept {
    const auto lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&a));
    const auto hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&b));
    return _mm_castsi128_ps(_mm_unpacklo_epi64(lo, hi));
}

inline __m128 contribution(__m128 dots, Stats stats, float d, float offset) noexcept {
    const auto scale = _mm_mul_ps(stats.d, _mm_set1_ps(d));
    const auto bias = _mm_mul_ps(stats.offset, _mm_set1_ps(offset));
    return _mm_fmadd_ps(scale, dots, bias);
}

// GEMV and leftover activation rows: share one activation across four outputs.
template<class Weight>
inline void one_row(const Weight* w, const BlockQ8_1* x, float* y,
                    std::size_t n, std::size_t blocks) noexcept {
    std::size_t col = 0;
    for (; col + 4 <= n; col += 4) {
        auto acc = _mm_setzero_ps();
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* v = w + col * blocks + b;
            const auto a = load_codes(x[b]);
            const auto dots = reduce_four(dot4(unpack(v[0]), a), dot4(unpack(v[blocks]), a),
                                          dot4(unpack(v[2 * blocks]), a), dot4(unpack(v[3 * blocks]), a));
            const auto dm = _mm256_cvtph_ps(_mm_set_epi32(
                load32(v + 3 * blocks), load32(v + 2 * blocks), load32(v + blocks), load32(v)));
            const auto stats = split_pairs(_mm256_castps256_ps128(dm), _mm256_extractf128_ps(dm, 1));
            acc = _mm_add_ps(acc, contribution(dots, stats, x[b].d, x[b].s));
        }
        _mm_storeu_ps(y + col, acc);
    }
    for (; col < n; ++col) {
        auto acc = _mm_setzero_ps();
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto& v = w[col * blocks + b];
            auto sum = fold_halves(dot4(unpack(v), load_codes(x[b])));
            sum = _mm_hadd_epi32(sum, sum);
            sum = _mm_hadd_epi32(sum, sum);
            const auto dm = _mm_cvtph_ps(_mm_cvtsi32_si128(load32(&v)));
            const auto ds = _mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + b)));
            const auto factors = _mm_mul_ps(dm, ds);
            acc = _mm_add_ss(acc, _mm_fmadd_ss(factors, _mm_cvtepi32_ps(sum), _mm_movehdup_ps(factors)));
        }
        y[col] = _mm_cvtss_f32(acc);
    }
}

// Four activation rows share each unpacked weight. Multiple output columns
// share their four activation loads, scales and precomputed sums.
template<std::size_t Cols, class Weight>
inline void four_rows(const Weight* w, const BlockQ8_1* x, float* y,
                      std::size_t n, std::size_t blocks) noexcept {
    __m128 acc[Cols]{};
    for (std::size_t b = 0; b < blocks; ++b) {
        const auto* a = x + b;
        const auto stats = split_pairs(pair_stats(a[0], a[blocks]),
                                       pair_stats(a[2 * blocks], a[3 * blocks]));
        const auto x0 = load_codes(a[0]);
        const auto x1 = load_codes(a[blocks]);
        const auto x2 = load_codes(a[2 * blocks]);
        const auto x3 = load_codes(a[3 * blocks]);
        for (std::size_t j = 0; j < Cols; ++j) {
            const auto& v = w[j * blocks + b];
            const auto q = unpack(v);
            const auto dots = reduce_four(dot4(q, x0), dot4(q, x1), dot4(q, x2), dot4(q, x3));
            const auto dm = _mm_cvtph_ps(_mm_cvtsi32_si128(load32(&v)));
            acc[j] = _mm_add_ps(acc[j], contribution(dots, stats, _mm_cvtss_f32(dm),
                                                     _mm_cvtss_f32(_mm_movehdup_ps(dm))));
        }
    }
    for (std::size_t j = 0; j < Cols; ++j) {
        alignas(16) float values[4];
        _mm_store_ps(values, acc[j]);
        for (std::size_t i = 0; i < 4; ++i) y[i * n + j] = values[i];
    }
}

template<class Weight>
void multiply(const Weight* w, const BlockQ8_1* x, float* y, std::size_t n,
              std::size_t blocks, std::size_t m) noexcept {
    if (m == 1) {
        one_row(w, x, y, n, blocks);
        return;
    }
    // Keep a panel of weights hot across the entire batch. At K=4096 a
    // 16-column panel occupies 40 KiB (Q4) or 48 KiB (Q5).
    constexpr std::size_t panel = 16;
    for (std::size_t first = 0; first < n; first += panel) {
        const auto width = std::min(n - first, panel);
        std::size_t row = 0;
        for (; row + 4 <= m; row += 4) {
            std::size_t col = first;
            for (; col + 4 <= first + width; col += 4) {
                four_rows<4>(w + col * blocks, x + row * blocks, y + row * n + col, n, blocks);
            }
            for (; col < first + width; ++col) {
                four_rows<1>(w + col * blocks, x + row * blocks, y + row * n + col, n, blocks);
            }
        }
        for (; row < m; ++row) {
            one_row(w + first * blocks, x + row * blocks, y + row * n + first, width, blocks);
        }
    }
}

}  // namespace
}  // namespace qgemv::detail
