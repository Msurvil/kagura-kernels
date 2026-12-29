// SPDX-License-Identifier: MIT
#pragma once

#include "kernels.hpp"

#include <immintrin.h>

namespace lora::detail {

template<WeightType T>
inline __m256 load8(const Element<T>* p) noexcept {
    if constexpr (T == WeightType::FP32) {
        return _mm256_loadu_ps(p);
    } else {
        const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        if constexpr (T == WeightType::FP16)
            return _mm256_cvtph_ps(bits);
        else
            return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
    }
}

inline float reduce(__m128 v) noexcept {
    const auto pairs = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
}

inline float reduce(__m256 v) noexcept {
    return reduce(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}

// Also used by the benchmark for an equally blocked dense base projection.
template<WeightType T, unsigned N>
void project_avx2(const Element<T>* matrix, std::size_t rows, std::size_t cols,
                  const float* x, float* dst, const std::size_t* indices) noexcept {
    // Independent accumulation chains hide FMA latency without exhausting YMMs.
    constexpr unsigned chains = N == 4 ? 2 : 4;
    constexpr unsigned block = 8 * chains;
    const float* src[N];
    for (unsigned t = 0; t < N; ++t) src[t] = x + indices[t] * cols;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto* w = matrix + row * cols;
        __m256 acc[N][chains]{};
        std::size_t k = 0;
        for (; k + block <= cols; k += block) {
            for (unsigned j = 0; j < chains; ++j) {
                const auto offset = k + j * 8;
                const auto weights = load8<T>(w + offset);
                for (unsigned t = 0; t < N; ++t) {
                    const auto v = _mm256_loadu_ps(src[t] + offset);
                    acc[t][j] = _mm256_fmadd_ps(weights, v, acc[t][j]);
                }
            }
        }
        for (unsigned t = 0; t < N; ++t) {
            if constexpr (chains == 4) {
                acc[t][0] = _mm256_add_ps(acc[t][0], acc[t][2]);
                acc[t][1] = _mm256_add_ps(acc[t][1], acc[t][3]);
            }
            acc[t][0] = _mm256_add_ps(acc[t][0], acc[t][1]);
        }
        for (; k + 8 <= cols; k += 8) {
            const auto weights = load8<T>(w + k);
            for (unsigned t = 0; t < N; ++t)
                acc[t][0] = _mm256_fmadd_ps(weights, _mm256_loadu_ps(src[t] + k), acc[t][0]);
        }
        float result[N];
        for (unsigned t = 0; t < N; ++t) result[t] = reduce(acc[t][0]);
        for (; k < cols; ++k) {
            const float weight = decode<T>(w[k]);
            for (unsigned t = 0; t < N; ++t) result[t] += weight * src[t][k];
        }
        for (unsigned t = 0; t < N; ++t) dst[indices[t] * rows + row] = result[t];
    }
}

}  // namespace lora::detail
