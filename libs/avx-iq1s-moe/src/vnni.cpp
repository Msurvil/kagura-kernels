// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "simd_internal.hpp"
#include "grid_simd.hpp"

#include <cstdint>

namespace iq1s_moe {

float dot_iq1s_vnni(const IQ1SBlock *blocks, std::size_t block_count,
                    const Int8ActivationBlock *activations) noexcept {
    float result = 0.0F;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi8(1);
    for (std::size_t index = 0; index < block_count; ++index) {
        const IQ1SBlock &block = blocks[index];
        const Int8ActivationBlock &activation = activations[index];
        __m256i accumulator = zero;
        for (std::size_t sub = 0; sub < kBlockWeights / 32U; ++sub) {
            const GridSubBlock fields(block, sub);
            const __m128i lo = _mm_unpacklo_epi64(fields.load(0U), fields.load(1U));
            const __m128i hi = _mm_unpacklo_epi64(fields.load(2U), fields.load(3U));
            const __m256i grid = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            const __m256i values = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(activation.values.data() + sub * 32U));

            // VPDPBUSD takes unsigned times signed bytes. Express the IQ1_S
            // numerator exactly as 8*(grid + 1) - (7 or 9), then apply the
            // odd multiplier. Even the block sum fits in 256*9*127*15.
            const __m256i correction = _mm256_set1_epi8(fields.sign() ? 9 : 7);
            const __m256i shifted = _mm256_add_epi8(grid, one);
            const __m256i dot = _mm256_dpbusd_avx_epi32(zero, shifted, values);
            const __m256i bias = _mm256_dpbusd_avx_epi32(zero, correction, values);
            const __m256i exact = _mm256_sub_epi32(_mm256_slli_epi32(dot, 3), bias);
            const __m256i multiplier = _mm256_set1_epi32(fields.multiplier());
            accumulator = _mm256_add_epi32(accumulator, _mm256_mullo_epi32(exact, multiplier));
        }
        alignas(32) std::int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), accumulator);
        std::int32_t integer_dot = 0;
        for (const auto lane : lanes) integer_dot += lane;
        result += static_cast<float>(integer_dot) * activation.scale * (fp16_to_fp32(block.d) * kIq1sDelta);
    }
    return result;
}

void dot_iq1s_vnni_multi(const IQ1SBlock *blocks, std::size_t block_count,
                         const Int8ActivationBlock *const *activations,
                         std::size_t input_count, float *outputs) noexcept {
    if (input_count == 0U) return;
    if (input_count > 5U) {
        for (std::size_t token = 0; token < input_count; ++token) {
            outputs[token] = dot_iq1s_vnni(blocks, block_count, activations[token]);
        }
        return;
    }

    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi8(1);
    __m256i accumulators[5];
    for (std::size_t token = 0; token < input_count; ++token) {
        accumulators[token] = zero;
        outputs[token] = 0.0F;
    }
    for (std::size_t index = 0; index < block_count; ++index) {
        const IQ1SBlock &block = blocks[index];
        for (std::size_t sub = 0; sub < kBlockWeights / 32U; ++sub) {
            const GridSubBlock fields(block, sub);
            const __m128i lo = _mm_unpacklo_epi64(fields.load(0U), fields.load(1U));
            const __m128i hi = _mm_unpacklo_epi64(fields.load(2U), fields.load(3U));
            const __m256i grid = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            const __m256i shifted = _mm256_add_epi8(grid, one);
            const __m256i correction = _mm256_set1_epi8(fields.sign() ? 9 : 7);
            const __m256i multiplier = _mm256_set1_epi32(fields.multiplier());
            for (std::size_t token = 0; token < input_count; ++token) {
                const __m256i values = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(activations[token][index].values.data() + sub * 32U));
                const __m256i dot = _mm256_dpbusd_avx_epi32(zero, shifted, values);
                const __m256i bias = _mm256_dpbusd_avx_epi32(zero, correction, values);
                const __m256i exact = _mm256_sub_epi32(_mm256_slli_epi32(dot, 3), bias);
                accumulators[token] = _mm256_add_epi32(
                    accumulators[token], _mm256_mullo_epi32(exact, multiplier));
            }
        }
        for (std::size_t token = 0; token < input_count; ++token) {
            alignas(32) std::int32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), accumulators[token]);
            std::int32_t integer_dot = 0;
            for (const std::int32_t lane : lanes) integer_dot += lane;
            outputs[token] += static_cast<float>(integer_dot) * activations[token][index].scale *
                              (fp16_to_fp32(block.d) * kIq1sDelta);
        }
        for (std::size_t token = 0; token < input_count; ++token) {
            accumulators[token] = zero;
        }
    }
}

} // namespace iq1s_moe
