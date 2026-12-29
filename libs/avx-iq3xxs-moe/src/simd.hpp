// SPDX-License-Identifier: MIT
#pragma once

#include "internal.hpp"
#include <immintrin.h>

namespace iq3xxs::detail {
namespace {

// Each lookup supplies eight PSIGNB control bytes, +1 or -1.
alignas(64) constexpr auto controls = [] {
    std::array<std::int64_t, 128> table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        std::uint64_t v = 0;
        for (int j = 0; j < 8; ++j)
            v |= std::uint64_t{(ksigns[i] & (1 << j)) ? 255u : 1u} << (8 * j);
        table[i] = std::bit_cast<std::int64_t>(v);
    }
    return table;
}();

template<int M>
inline __m256i unpack(const Byte* indices, std::uint32_t word) noexcept {
    __m256i mag;
    if constexpr (M >= 7) {
        // Gather frees registers for the larger set of token accumulators.
        const auto ids = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(indices));
        mag = _mm256_i32gather_epi32(reinterpret_cast<const int*>(iq3xxs_grid.data()),
                                     _mm256_cvtepu8_epi32(ids), 4);
    } else {
        const auto& g = iq3xxs_grid;
        mag = _mm256_setr_epi32(
            g[indices[0]], g[indices[1]], g[indices[2]], g[indices[3]],
            g[indices[4]], g[indices[5]], g[indices[6]], g[indices[7]]);
    }
    const __m256i sign = _mm256_set_epi64x(
        controls[(word >> 21) & 127], controls[(word >> 14) & 127],
        controls[(word >> 7) & 127], controls[word & 127]);
    return _mm256_sign_epi8(mag, sign);
}

inline __m256i accumulate(__m256i sum, __m256i w, __m256i scale, const std::int8_t* q) noexcept {
    const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
    // Apply the activation sign to the weights so even -128 is exact.
    // Pair sums are bounded by 2*62*128 = 15872, so PMADDUBSW never clips.
    const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(w, x));
#if defined(IQ3XXS_USE_VNNI)
    return _mm256_dpwssd_avx_epi32(sum, pairs, scale);
#else
    return _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, scale));
#endif
}

inline int reduce(__m256i v) noexcept {
    auto s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

template<int M>
void batch(MatrixView w, const BlockQ8K* x, float* y) noexcept {
    const std::size_t blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = row_ptr(w, r);
        float result[M]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto* p = row + b * sizeof(BlockIQ3XXS);
            const float d = quarter_scale(p);
            const auto* qs = p + 2;
            __m256i sums[M]{};
            for (int s = 0; s < 8; ++s) {
                const auto word = read_word(qs + 64 + 4 * s);
                const auto weights = unpack<M>(qs + 8 * s, word);
                const auto scale = _mm256_set1_epi16(static_cast<short>(2 * (word >> 28) + 1));
                for (int t = 0; t < M; ++t)
                    sums[t] = accumulate(sums[t], weights, scale, x[t * blocks + b].qs + 32 * s);
            }
            // Reduce before conversion to match the scalar rounding order.
            for (int t = 0; t < M; ++t)
                result[t] += static_cast<float>(reduce(sums[t])) * (d * x[t * blocks + b].d);
        }
        for (int t = 0; t < M; ++t)
            y[t * w.rows + r] = result[t];
    }
}

void run_batch(MatrixView w, std::size_t m, const BlockQ8K* x, float* y) noexcept {
    static constexpr decltype(&batch<1>) kernels[] = {
        batch<1>, batch<2>, batch<3>, batch<4>, batch<5>, batch<6>, batch<7>, batch<8>
    };
    kernels[m - 1](w, x, y);
}

} // namespace
} // namespace iq3xxs::detail
