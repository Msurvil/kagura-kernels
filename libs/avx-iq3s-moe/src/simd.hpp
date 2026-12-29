// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"
#include <immintrin.h>

namespace iq3s::detail {
namespace {
using V = __m256i;

inline V decode32(const std::byte* w, int g) noexcept {
    const auto* indices = w + offsetof(BlockIQ3S, qs) + 8 * g;
    const auto lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(indices));
    const V high = _mm256_set1_epi32(load<std::uint8_t>(w + offsetof(BlockIQ3S, qh) + g));
    const V shifted = _mm256_sllv_epi32(high, _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1));
    const V index = _mm256_or_si256(_mm256_cvtepu8_epi32(lo),
                                    _mm256_and_si256(shifted, _mm256_set1_epi32(256)));
    const V magnitude = _mm256_i32gather_epi32(reinterpret_cast<const int*>(iq3s_grid.data()), index, 4);

    const V packed = _mm256_set1_epi32(load<int>(w + offsetof(BlockIQ3S, signs) + 4 * g));
    const V repeated = _mm256_shuffle_epi8(packed, _mm256_set_epi64x(
        0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0));
    const V bits = _mm256_set1_epi64x(std::bit_cast<long long>(0x8040201008040201ULL));
    const V negative = _mm256_cmpeq_epi8(_mm256_and_si256(repeated, bits), bits);
    const V signs = _mm256_or_si256(negative, _mm256_set1_epi8(1));

    // Bias signed weights by 16 for u8*s8 instructions. This keeps the entire
    // activation range, including -128, and avoids a sign operation per token.
    return _mm256_add_epi8(_mm256_sign_epi8(magnitude, signs), _mm256_set1_epi8(16));
}

inline V group_scales(const std::byte* w) noexcept {
    const V packed = _mm256_set1_epi32(load<int>(w + offsetof(BlockIQ3S, scales)));
    const V unpacked = _mm256_srlv_epi32(packed, _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
    const V nibbles = _mm256_and_si256(unpacked, _mm256_set1_epi32(15));
    // Each multiplier covers two 16-element sums.
    return _mm256_add_epi16(_mm256_mullo_epi32(nibbles, _mm256_set1_epi32(0x20002)),
                            _mm256_set1_epi16(1));
}

inline int reduce(V sum) noexcept {
    auto v = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
    return _mm_cvtsi128_si32(v);
}

#ifdef IQ3S_USE_VNNI
inline V dot4(V w, V x) noexcept {
#ifdef IQ3S_TEST_VNNI_LANES
    // No saturation is possible for biased IQ3_S weights (1..31).
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));
#else
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, x);
#endif
}
#endif

template<int M>
void kernel(MatrixView w, const BlockQ8K* x, float* y) noexcept {
    const auto blocks = w.cols / QK_K;
    const BlockQ8K* token[M];
    for (int t = 0; t < M; ++t) token[t] = x + static_cast<std::size_t>(t) * blocks;

    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.bytes.data() + r * w.stride_bytes;
        float sums[M]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* raw = row + b * sizeof(BlockIQ3S);
            const V scales = group_scales(raw);
            V acc[M];
            for (int t = 0; t < M; ++t) {
                const V correction = _mm256_madd_epi16(load<V>(token[t][b].bsums), scales);
                acc[t] = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(correction, 4));
            }
#ifdef IQ3S_USE_VNNI
            for (int g = 0; g < 8; g += 2) {
                const V a = decode32(raw, g);
                const V c = decode32(raw, g + 1);
                const V order = _mm256_setr_epi32(g, g, g+1, g+1, g, g, g+1, g+1);
                const V scale = _mm256_permutevar8x32_epi32(scales, order);
                for (int t = 0; t < M; ++t) {
                    const auto* q = token[t][b].qs + g * 32;
                    // Four products fit in int16 (4 * 31 * 128 <= 15872).
                    const V pair = _mm256_packs_epi32(dot4(a, load<V>(q)), dot4(c, load<V>(q + 32)));
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(pair, scale));
                }
            }
#else
            for (int g = 0; g < 8; ++g) {
                const V weights = decode32(raw, g);
                const V scale = _mm256_permutevar8x32_epi32(scales, _mm256_set1_epi32(g));
                for (int t = 0; t < M; ++t) {
                    const V values = load<V>(token[t][b].qs + g * 32);
                    const V pair = _mm256_maddubs_epi16(weights, values);
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(pair, scale));
                }
            }
#endif
            const float d = fp16_to_fp32(load<std::uint16_t>(raw));
            for (int t = 0; t < M; ++t) {
                sums[t] += (d * token[t][b].d) * static_cast<float>(reduce(acc[t]));
            }
        }
        for (int t = 0; t < M; ++t) y[static_cast<std::size_t>(t) * w.rows + r] = sums[t];
    }
}

inline void dispatch_batch(MatrixView w, const BlockQ8K* x, std::size_t m, float* y) noexcept {
    using Batch = void (*)(MatrixView, const BlockQ8K*, float*) noexcept;
    static constexpr Batch kernels[] = {kernel<1>, kernel<2>, kernel<3>, kernel<4>,
                                        kernel<5>, kernel<6>, kernel<7>, kernel<8>};
    kernels[m - 1](w, x, y);
}
} // namespace
} // namespace iq3s::detail
