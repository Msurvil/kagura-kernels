// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"
#include <avx_iq1m/grid.hpp>
#include <immintrin.h>

namespace avx_iq1m::detail {

// For grid entry g and sign e in {-1,1}, store u=(8*g+e+9)/2 in [0,9].
// The high index bit selects the negative offset. This table is shared by
// both kernels and does not depend on the model.
consteval auto make_unsigned_grid() {
    std::array<long long, 4096> table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        long long word = 0;
        for (unsigned lane = 0; lane < 8; ++lane) {
            const int u = 4 * iq1s_grid[i % 2048][lane] + (i < 2048 ? 5 : 4);
            word |= static_cast<long long>(u) << (8 * lane);
        }
        table[i] = word;
    }
    return table;
}
alignas(64) inline constexpr auto unsigned_grid = make_unsigned_grid();

namespace {

struct VnniWeights {
    static __m256i prepare(__m256i u, __m256i s) noexcept {
        // Both bytes use the same multiplier and 9*15 < 256, so a word
        // multiply scales two unsigned bytes without cross-byte carries.
        return _mm256_mullo_epi16(u, s);
    }
};

inline __m256i lookup(__m128i indices) noexcept {
    return _mm256_i32gather_epi64(unsigned_grid.data(), _mm_cvtepu16_epi32(indices), 8);
}

inline __m256i odd_scales(const std::uint8_t* p) noexcept {
    const __m128i words = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const auto twice = _mm256_cvtepu16_epi32(_mm_unpacklo_epi16(words, words));
    const auto pairs = _mm256_srlv_epi32(twice, _mm256_setr_epi32(0,6,0,6,0,6,0,6));
    const auto spaced = _mm256_or_si256(pairs, _mm256_slli_epi32(pairs, 13));
    const auto codes = _mm256_and_si256(spaced, _mm256_set1_epi32(0x00070007));
    return _mm256_add_epi16(_mm256_slli_epi16(codes, 1), _mm256_set1_epi16(1));
}

inline int horizontal_sum(__m256i x) noexcept {
    auto s = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

template<std::size_t M, class Dot>
void kernel(MatrixView w, const BlockQ8K* x, float* y) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* p = row_ptr(w, r);
        float total[M]{};
        for (std::size_t k = 0; k < blocks; ++k, p += sizeof(BlockIQ1M)) {
            const auto scales = odd_scales(p + 48);
            __m256i sums[M]{};
            const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            const auto hi = _mm256_cvtepu8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)));
            // Split each qh byte into two nibbles, then interleave with qs.
            const auto top = _mm256_and_si256(_mm256_or_si256(hi, _mm256_slli_epi16(hi, 4)),
                                               _mm256_set1_epi16(0x0f0f));
            const auto first = _mm256_unpacklo_epi8(lo, top);
            const auto second = _mm256_unpackhi_epi8(lo, top);
            const auto accumulate = [&](int chunk, __m128i indices) {
                const auto pair = _mm256_permutevar8x32_epi32(scales, _mm256_set1_epi32(chunk));
                const auto s = _mm256_shuffle_epi8(pair, _mm256_set_m128i(
                    _mm_set1_epi16(0x0302), _mm_set1_epi16(0x0100)));
                const auto weights = Dot::prepare(lookup(indices), s);
                for (std::size_t t = 0; t < M; ++t) {
                    const auto* q = x[t * blocks + k].qs + 32 * chunk;
                    const auto activation = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
                    sums[t] = Dot::add(sums[t], weights, activation, s);
                }
            };
            const auto accumulate_eight_indices = [&](int start, __m128i indices) {
                accumulate(start, indices);
                accumulate(start + 1, _mm_srli_si128(indices, 8));
            };
            accumulate_eight_indices(0, _mm256_castsi256_si128(first));
            accumulate_eight_indices(2, _mm256_castsi256_si128(second));
            accumulate_eight_indices(4, _mm256_extracti128_si256(first, 1));
            accumulate_eight_indices(6, _mm256_extracti128_si256(second, 1));
            const float d = block_scale(p + 48) * 0.125f;
            for (std::size_t t = 0; t < M; ++t) {
                const auto& q = x[t * blocks + k];
                const auto bs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.bsums));
                const auto bias = _mm256_madd_epi16(bs, scales);
                // Sum of (2*u-9)*scale*q, with bias computed once per 256 weights.
                const auto nine = _mm256_add_epi32(bias, _mm256_slli_epi32(bias, 3));
                const auto dot = _mm256_sub_epi32(_mm256_slli_epi32(sums[t], 1), nine);
                total[t] += (d * q.d) * static_cast<float>(horizontal_sum(dot));
            }
        }
        for (std::size_t t = 0; t < M; ++t) y[t * w.rows + r] = total[t];
    }
}

template<class Dot>
void dispatch(MatrixView w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    switch (m) {
        case 1: return kernel<1, Dot>(w, x, y);
        case 2: return kernel<2, Dot>(w, x, y);
        case 3: return kernel<3, Dot>(w, x, y);
        case 4: return kernel<4, Dot>(w, x, y);
        case 5: return kernel<5, Dot>(w, x, y);
        case 6: return kernel<6, Dot>(w, x, y);
        case 7: return kernel<7, Dot>(w, x, y);
        case 8: return kernel<8, Dot>(w, x, y);
    }
}

} // namespace
} // namespace avx_iq1m::detail
