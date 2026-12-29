// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"

#include <immintrin.h>
#include <utility>

namespace iq2s::detail {
namespace {

inline __m256i decode32(const std::uint8_t* low, unsigned high) noexcept {
    // Load four eight-byte codewords independently. No gather or unpack loop.
    const auto a = iq2s_grid[low[0] | ((high << 8) & 768)];
    const auto b = iq2s_grid[low[1] | ((high << 6) & 768)];
    const auto c = iq2s_grid[low[2] | ((high << 4) & 768)];
    const auto d = iq2s_grid[low[3] | ((high << 2) & 768)];
    const auto mags = _mm256_set_epi64x(static_cast<long long>(d), static_cast<long long>(c),
                                        static_cast<long long>(b), static_cast<long long>(a));

    int signs;
    std::memcpy(&signs, low + 32, sizeof(signs));
    const auto spread = _mm256_shuffle_epi8(
        _mm256_set1_epi32(signs),
        _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL, 0x0101010101010101LL, 0));
    const auto bits = _mm256_set1_epi64x(std::bit_cast<long long>(0x8040201008040201ULL));
    const auto neg = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bits), bits);
    return _mm256_sub_epi8(_mm256_xor_si256(mags, neg), neg);
}

// Each AVX2 pair sum needs a scale. VNNI produces four-way sums in
// dwords, so multiply the low signed halfword and zero the high one.
template<unsigned Group>
inline __m256i scales32(unsigned packed) noexcept {
    static_assert(Group == 2 || Group == 4);
    alignas(32) static constexpr auto table = [] {
        std::array<std::array<short, 16>, 256> factors{};
        for (unsigned i = 0; i < 256; ++i) {
            for (unsigned j = 0; j < 16; j += Group / 2) {
                const auto nibble = j < 8 ? i & 15 : i >> 4;
                factors[i][j] = static_cast<short>(2 * nibble + 1);
            }
        }
        return factors;
    }();
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(table[packed].data()));
}

template<class Dot>
inline __m256i accumulate(__m256i acc, __m256i w, __m256i scale,
                          const std::int8_t* q, Dot dot) noexcept {
    const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
    // Move the activation signs onto the weights. The unsigned operand can
    // represent abs(-128). Even four products fit int16: 4*128*43 = 22016.
    const auto u = _mm256_abs_epi8(x);
    const auto s = _mm256_sign_epi8(w, x);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(dot(u, s), scale));
}

inline int reduce(__m256i v) noexcept {
    auto x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_srli_si128(x, 4)));
}

template<unsigned Group, class Dot, std::size_t... T>
void batch(const MatrixView& w, const BlockQ8K* x, float* y, Dot dot,
           std::index_sequence<T...>) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.bytes.data() + r * w.stride();
        float sums[sizeof...(T)]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* raw = reinterpret_cast<const std::uint8_t*>(row + b * sizeof(BlockIQ2S));
            const auto* low = raw + offsetof(BlockIQ2S, qs);
            const auto* high = raw + offsetof(BlockIQ2S, qh);
            const auto* scales = raw + offsetof(BlockIQ2S, scales);
            std::uint16_t half;
            std::memcpy(&half, raw, sizeof(half));
            const float d = fp16_to_fp32(half) * 0.125f;

            __m256i acc[sizeof...(T)]{};
            for (unsigned i = 0; i < 8; ++i) {
                const auto weights = decode32(low + 4 * i, high[i]);
                const auto factors = scales32<Group>(scales[i]);
                ((acc[T] = accumulate(acc[T], weights, factors,
                                      x[T * blocks + b].qs + 32 * i, dot)), ...);
            }
            ((sums[T] += static_cast<float>(reduce(acc[T])) * (d * x[T * blocks + b].d)), ...);
        }
        ((y[T * w.rows + r] = sums[T]), ...);
    }
}

template<unsigned Group, class Dot>
void run_batch(const MatrixView& w, std::size_t tokens, const BlockQ8K* x, float* y, Dot dot) noexcept {
    // Tokens have already been range checked. Each specialization decodes once
    // and keeps a separate integer accumulator for every token in the tile.
    switch (tokens) {
    case 1: return batch<Group>(w, x, y, dot, std::make_index_sequence<1>{});
    case 2: return batch<Group>(w, x, y, dot, std::make_index_sequence<2>{});
    case 3: return batch<Group>(w, x, y, dot, std::make_index_sequence<3>{});
    case 4: return batch<Group>(w, x, y, dot, std::make_index_sequence<4>{});
    case 5: return batch<Group>(w, x, y, dot, std::make_index_sequence<5>{});
    case 6: return batch<Group>(w, x, y, dot, std::make_index_sequence<6>{});
    case 7: return batch<Group>(w, x, y, dot, std::make_index_sequence<7>{});
    case 8: return batch<Group>(w, x, y, dot, std::make_index_sequence<8>{});
    }
}

} // namespace
} // namespace iq2s::detail
