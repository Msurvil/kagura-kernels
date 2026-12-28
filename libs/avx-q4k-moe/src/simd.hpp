// SPDX-License-Identifier: MIT
#pragma once
#include "detail.hpp"

#include <immintrin.h>

namespace avx_q4k_moe::detail {
namespace {

inline __m256i load256(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

inline int reduce(__m256i v) noexcept {
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum = _mm_add_epi32(sum, _mm_unpackhi_epi64(sum, sum));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtsi128_si32(sum);
}

// Reduce four tokens together so that the conversion, rescaling and
// accumulation across blocks all stay in packed FP32.
inline __m128 reduce_four(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    const auto sums = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    return _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(sums),
                                         _mm256_extracti128_si256(sums, 1)));
}

// Every 64 weights share one load, nibble extraction and pair of scales
// across all M tokens. A full block dot is bounded by 256*15*128*63,
// so integer reduction before floating-point scaling is exact.
template<class Dot, std::size_t M>
void run(MatrixView weights, std::size_t rows, std::size_t blocks,
         const BlockQ8K* input, float* output) noexcept {
    const auto mask = _mm256_set1_epi8(15);
    for (std::size_t r = 0; r < rows; ++r) {
        float sums[M]{};
        const auto* row = weights.data + r * weights.row_stride;
        for (std::size_t k = 0; k < blocks; ++k) {
            const auto& w = row[k];
            const auto fields = decode(w);
            __m256i dots[M]{};
            for (int pair = 0; pair < 4; ++pair) {
                const auto bytes = load256(w.qs + 32 * pair);
                const auto lo = _mm256_and_si256(bytes, mask);
                const auto hi = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask);
                const Dot dot(fields.scales[2 * pair], fields.scales[2 * pair + 1]);
                for (std::size_t t = 0; t < M; ++t) {
                    const auto* x = input[t * blocks + k].qs + 64 * pair;
                    dots[t] = dot(dots[t], lo, hi, load256(x), load256(x + 32));
                }
            }
            // Each 32-weight min is paired with two signed 16-element sums.
            const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(fields.mins));
            const auto mins = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(bytes, bytes));
            const float d = from_half(w.d), dm = from_half(w.dmin);
            for (std::size_t t = 0; t + 4 <= M; t += 4) {
                const auto& a = input[t * blocks + k];
                const auto& b = input[(t + 1) * blocks + k];
                const auto& c = input[(t + 2) * blocks + k];
                const auto& e = input[(t + 3) * blocks + k];
                const auto dot = reduce_four(dots[t], dots[t + 1], dots[t + 2], dots[t + 3]);
                const auto correction = reduce_four(
                    _mm256_madd_epi16(mins, load256(a.bsums)), _mm256_madd_epi16(mins, load256(b.bsums)),
                    _mm256_madd_epi16(mins, load256(c.bsums)), _mm256_madd_epi16(mins, load256(e.bsums)));
                const auto diff = _mm_sub_ps(_mm_mul_ps(_mm_set1_ps(d), dot),
                                             _mm_mul_ps(_mm_set1_ps(dm), correction));
                const auto term = _mm_mul_ps(_mm_setr_ps(a.d, b.d, c.d, e.d), diff);
                _mm_storeu_ps(sums + t, _mm_add_ps(_mm_loadu_ps(sums + t), term));
            }
            for (std::size_t t = M / 4 * 4; t < M; ++t) {
                const auto& x = input[t * blocks + k];
                const auto correction = _mm256_madd_epi16(mins, load256(x.bsums));
                sums[t] += x.d * (d * static_cast<float>(reduce(dots[t])) -
                                   dm * static_cast<float>(reduce(correction)));
            }
        }
        for (std::size_t t = 0; t < M; ++t) output[t * rows + r] = sums[t];
    }
}

template<class Dot>
void run_batch(MatrixView weights, std::size_t rows, std::size_t blocks, std::size_t m,
               const BlockQ8K* input, float* output) noexcept {
    switch (m) {
    case 1: return run<Dot, 1>(weights, rows, blocks, input, output);
    case 2: return run<Dot, 2>(weights, rows, blocks, input, output);
    case 3: return run<Dot, 3>(weights, rows, blocks, input, output);
    case 4: return run<Dot, 4>(weights, rows, blocks, input, output);
    case 5: return run<Dot, 5>(weights, rows, blocks, input, output);
    case 6: return run<Dot, 6>(weights, rows, blocks, input, output);
    case 7: return run<Dot, 7>(weights, rows, blocks, input, output);
    case 8: return run<Dot, 8>(weights, rows, blocks, input, output);
    }
}

} // namespace
} // namespace avx_q4k_moe::detail
