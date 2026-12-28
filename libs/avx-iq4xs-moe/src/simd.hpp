// SPDX-License-Identifier: MIT
#pragma once
#include "detail.hpp"
#include <immintrin.h>

namespace iq4xs::detail {
namespace {

inline int reduce(__m256i x) noexcept {
    auto lo = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(lo, _mm_srli_si128(lo, 4)));
}

inline __m256i decode_scales(const std::byte* p) noexcept {
    std::uint16_t high;
    int low;
    std::memcpy(&high, p + 2, 2);
    std::memcpy(&low, p + 4, 4);
    const auto lo = _mm256_srlv_epi32(_mm256_set1_epi32(low),
                                      _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
    const auto hi = _mm256_srlv_epi32(_mm256_set1_epi32(high << 4),
                                      _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14));
    const auto merged = _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi32(15)),
                                        _mm256_and_si256(hi, _mm256_set1_epi32(48)));
    return _mm256_sub_epi32(merged, _mm256_set1_epi32(32));
}

inline __m256i decode_weights(const std::byte* p, __m256i table) noexcept {
    __m128i codes;
    std::memcpy(&codes, p, sizeof codes);
    const auto both = _mm256_broadcastsi128_si256(codes);
    const auto indices = _mm256_blend_epi32(both, _mm256_srli_epi16(both, 4), 0xf0);
    return _mm256_shuffle_epi8(table, _mm256_and_si256(indices, _mm256_set1_epi8(15)));
}

template<class Ops, unsigned M>
void batch(MatrixView w, const BlockQ8K* x, float* y) noexcept {
    __m128i lut;
    std::memcpy(&lut, kvalues_iq4nl, sizeof lut);
    const auto table = Ops::table(_mm256_broadcastsi128_si256(lut));
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.bytes.data() + r * w.stride_bytes;
        float sums[M]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = row + b * sizeof(BlockIQ4XS);
            std::uint16_t d_bits;
            std::memcpy(&d_bits, p, 2);
            const auto ls = decode_scales(p);
            alignas(32) int scales[8];
            std::memcpy(scales, &ls, sizeof ls);
            __m256i acc[M]{};
            for (unsigned g = 0; g < 8; ++g) {
                const auto weights = decode_weights(p + 8 + 16 * g, table);
                const auto factor = Ops::factor(scales[g]);
                for (unsigned t = 0; t < M; ++t) {
                    __m256i a;
                    std::memcpy(&a, x[t * blocks + b].qs + 32 * g, sizeof a);
                    acc[t] = _mm256_add_epi32(acc[t], Ops::dot(weights, a, factor));
                }
            }
            const float d = half_to_float(d_bits);
            for (unsigned t = 0; t < M; ++t) {
                const auto& a = x[t * blocks + b];
                const int dot = reduce(Ops::correct(acc[t], ls, a));
                sums[t] += static_cast<float>(dot) * (d * a.d);
            }
        }
        for (unsigned t = 0; t < M; ++t) y[t * w.rows + r] = sums[t];
    }
}

template<class Ops>
void run(MatrixView w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    using Batch = void (*)(MatrixView, const BlockQ8K*, float*) noexcept;
    static constexpr Batch kernels[] = {
        batch<Ops, 1>, batch<Ops, 2>, batch<Ops, 3>, batch<Ops, 4>,
        batch<Ops, 5>, batch<Ops, 6>, batch<Ops, 7>, batch<Ops, 8>
    };
    kernels[m - 1](w, x, y);
}

} // namespace
} // namespace iq4xs::detail
