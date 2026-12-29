// SPDX-License-Identifier: MIT
// Instantiated in separate translation units with different ISA flags.
#pragma once

#include "internal.hpp"
#include <iq1s/grid.hpp>

#include <immintrin.h>
#include <type_traits>
#include <utility>

namespace iq1s::detail {
namespace {

#if defined(_MSC_VER)
#define IQ1S_INLINE __forceinline
#else
#define IQ1S_INLINE inline __attribute__((always_inline))
#endif

// Each byte holds two two-bit values four positions apart. The same 8 KiB
// table feeds both decoders, with no repacking of the input matrices.
alignas(32) constexpr auto pairs = [] {
    std::array<int, 2048> table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        const unsigned word = packed_grid[i];
        unsigned result = 0;
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned lo = (word >> (2 * j)) & 3;
            const unsigned hi = (word >> (8 + 2 * j)) & 3;
            result |= (lo | (hi << 2)) << (8 * j);
        }
        table[i] = int(result);
    }
    return table;
}();

// Lower lane selects the first member of each pair, upper lane the second.
alignas(32) constexpr unsigned char decode_lut[32] = {
    0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 1, 1, 1, 0, 2, 2, 2, 0, 0, 0, 0, 0,
};

IQ1S_INLINE __m256i load256(const void* ptr) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(ptr));
}

template<bool Deferred>
IQ1S_INLINE __m256i decode(const std::uint8_t* qs, unsigned h, __m256i lut) noexcept {
    const __m128i group = _mm_setr_epi32(
        pairs[qs[0] | ((h & 7) << 8)], pairs[qs[1] | (((h >> 3) & 7) << 8)],
        pairs[qs[2] | (((h >> 6) & 7) << 8)], pairs[qs[3] | (((h >> 9) & 7) << 8)]);
    const __m256i encoded = _mm256_broadcastsi128_si256(group);
    __m256i w;
    if constexpr (Deferred) {
        w = _mm256_shuffle_epi8(lut, encoded);
    } else {
        const __m256i shifts = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
        w = _mm256_and_si256(_mm256_srlv_epi32(encoded, shifts), _mm256_set1_epi8(3));
    }
    // Reunite each grid entry's low and high four weights.
    return _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

IQ1S_INLINE int horizontal_sum(__m256i x) noexcept {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}

// The unsigned multiplicand is (w + 1). In eighths the correction is
// odd_scale * (-8 +/- 1) for both 16-byte sums belonging to a subblock.
IQ1S_INLINE __m256i corrections(const BlockIQ1S& block) noexcept {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.qh));
    const __m128i odd = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(h, 11), _mm_set1_epi16(14)),
                                     _mm_set1_epi16(1));
    const __m128i sign = _mm_srai_epi16(h, 15);
    const __m128i factor = _mm_add_epi16(_mm_set1_epi16(-7), _mm_add_epi16(sign, sign));
    const __m128i c = _mm_mullo_epi16(odd, factor);
    return _mm256_set_m128i(_mm_unpackhi_epi16(c, c), _mm_unpacklo_epi16(c, c));
}

template<std::size_t... T, class F>
IQ1S_INLINE void tokens(std::index_sequence<T...>, F f) noexcept {
    (f(std::integral_constant<std::size_t, T>{}), ...);
}

// Each half holds four token sums after the two horizontal adds.
// Combining the halves finishes all four reductions in parallel.
template<std::size_t Start, std::size_t M>
IQ1S_INLINE __m128 reduce_four(const __m256i (&partial)[M], const BlockQ8K* q,
                               std::size_t n, float scale) noexcept {
    const auto lane = [&](std::size_t t) {
        return t < M ? partial[t] : _mm256_setzero_si256();
    };
    const auto activation_scale = [&](std::size_t t) { return t < M ? q[t * n].d : 0.0f; };
    const __m256i lo = _mm256_hadd_epi32(lane(Start), lane(Start + 1));
    const __m256i hi = _mm256_hadd_epi32(lane(Start + 2), lane(Start + 3));
    const __m256i halves = _mm256_hadd_epi32(lo, hi);
    const __m128i totals = _mm_add_epi32(_mm256_castsi256_si128(halves),
                                         _mm256_extracti128_si256(halves, 1));
    const __m128 scales = _mm_setr_ps(activation_scale(Start), activation_scale(Start + 1),
                                      activation_scale(Start + 2), activation_scale(Start + 3));
    return _mm_mul_ps(_mm_cvtepi32_ps(totals), _mm_mul_ps(scales, _mm_set1_ps(scale)));
}

// Dot supplies the ISA-specific scale and multiply-add operations. The largest
// byte product pair fits int16 even at odd scale 15 and activation -128.
template<class Dot, bool Deferred, std::size_t M>
void multiply(MatrixView matrix, const BlockQ8K* x, float* y) noexcept {
    __m256i lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(decode_lut));
    const std::size_t n = matrix.cols / QK_K;
    constexpr auto batch = std::make_index_sequence<M>{};
    const BlockIQ1S* block = matrix.blocks.data();
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        float output[max_tokens]{};
        __m128 first{}, last{};
        for (std::size_t b = 0; b < n; ++b, ++block) {
            __m256i partial[M]{};
            int total[M]{};
            for (unsigned sb = 0; sb < 8; ++sb) {
#if defined(__GNUC__) && !defined(__clang__)
                // GCC can rematerialize the LUT at every shuffle in the two
                // largest batches. A tied register constraint keeps it live
                // across iterations without emitting an instruction.
                if constexpr (Deferred && M >= 7) __asm__("" : "+x"(lut));
#endif
                const unsigned h = block->qh[sb];
                const int odd = 1 + 2 * int((h >> 12) & 7);
                const __m256i w = decode<Deferred>(block->qs + 4 * sb, h, lut);
                if constexpr (Deferred) {
                    const Dot dot(w, odd);
                    tokens(batch, [&](auto t) {
                        partial[t] = dot.add(partial[t], load256(x[t * n + b].qs + 32 * sb));
                    });
                } else {
                    const Dot dot(w, 1);
                    const int adjust = (h & 0x8000) ? -9 : -7;
                    tokens(batch, [&](auto t) {
                        const auto& q = x[t * n + b];
                        const __m256i a = load256(q.qs + 32 * sb);
                        const int raw = horizontal_sum(dot.add(_mm256_setzero_si256(), a));
                        const int sum = q.bsums[2 * sb] + q.bsums[2 * sb + 1];
                        total[t] += odd * (8 * raw + adjust * sum);
                    });
                }
            }
            if constexpr (Deferred) {
                const __m256i factors = corrections(*block);
                tokens(batch, [&](auto t) {
                    const __m256i sums = load256(x[t * n + b].bsums);
                    const __m256i bias = _mm256_madd_epi16(sums, factors);
                    partial[t] = _mm256_add_epi32(_mm256_slli_epi32(partial[t], 3), bias);
                    if constexpr (M < 4) total[t] = horizontal_sum(partial[t]);
                });
            }
            const float scale = from_half(block->d) * 0.125f;
            if constexpr (Deferred && M >= 4) {
                first = _mm_add_ps(first, reduce_four<0>(partial, x + b, n, scale));
                if constexpr (M > 4)
                    last = _mm_add_ps(last, reduce_four<4>(partial, x + b, n, scale));
            } else {
                tokens(batch, [&](auto t) {
                    output[t] += float(total[t]) * (scale * x[t * n + b].d);
                });
            }
        }
        if constexpr (Deferred && M >= 4) {
            _mm_storeu_ps(output, first);
            if constexpr (M > 4) _mm_storeu_ps(output + 4, last);
        }
        tokens(batch, [&](auto t) { y[t * matrix.rows + row] = output[t]; });
    }
}

template<class Dot, bool Deferred>
void run(MatrixView matrix, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    switch (m) {
        case 1: return multiply<Dot, Deferred, 1>(matrix, x, y);
        case 2: return multiply<Dot, Deferred, 2>(matrix, x, y);
        case 3: return multiply<Dot, Deferred, 3>(matrix, x, y);
        case 4: return multiply<Dot, Deferred, 4>(matrix, x, y);
        case 5: return multiply<Dot, Deferred, 5>(matrix, x, y);
        case 6: return multiply<Dot, Deferred, 6>(matrix, x, y);
        case 7: return multiply<Dot, Deferred, 7>(matrix, x, y);
        case 8: return multiply<Dot, Deferred, 8>(matrix, x, y);
    }
}

#undef IQ1S_INLINE
} // namespace
} // namespace iq1s::detail
