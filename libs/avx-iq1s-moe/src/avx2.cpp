// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "simd_internal.hpp"
#include "grid_simd.hpp"

#include <algorithm>
#include <cstddef>

namespace iq1s_moe {

float dot_iq1s_avx2(const IQ1SBlock *blocks, std::size_t block_count,
                    const float *input) noexcept {
    __m256 accumulator = _mm256_setzero_ps();
    for (std::size_t index = 0; index < block_count; ++index) {
        const IQ1SBlock &block = blocks[index];
        const float super_scale = fp16_to_fp32(block.d);
        for (std::size_t sub = 0; sub < kBlockWeights / 32U; ++sub) {
            static constexpr float offsets[] = {kIq1sDelta, -kIq1sDelta};
            const GridSubBlock fields(block, sub);
            const float factor = super_scale * static_cast<float>(fields.multiplier());
            const __m256 scale = _mm256_set1_ps(factor);
            const __m256 delta = _mm256_set1_ps(offsets[fields.sign()]);
            const auto accumulate = [&](std::size_t group) {
                const __m256i integers = _mm256_cvtepi8_epi32(fields.load(group));
                const __m256 grid = _mm256_cvtepi32_ps(integers);
                const __m256 weights = _mm256_mul_ps(scale, _mm256_add_ps(grid, delta));
                const __m256 values = _mm256_loadu_ps(input + sub * 32U + group * kGroupWeights);
                accumulator = _mm256_fmadd_ps(values, weights, accumulator);
            };
            // Constant shifts for the four high-index fields in the same qh word.
            accumulate(0U);
            accumulate(1U);
            accumulate(2U);
            accumulate(3U);
        }
        input += kBlockWeights;
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, accumulator);
    float sum = 0.0F;
    for (float lane : lanes) {
        sum += lane;
    }
    return sum;
}

void dot_iq1s_avx2_multi(const IQ1SBlock *blocks, std::size_t block_count,
                         const float *const *inputs, std::size_t input_count,
                         float *outputs) noexcept {
    if (input_count == 0U) return;
    // The routed micro-kernel is deliberately sized for the largest batch used
    // by the MoE API. Keep a correct fallback for callers with a larger batch.
    if (input_count > 5U) {
        for (std::size_t token = 0; token < input_count; ++token) {
            outputs[token] = dot_iq1s_avx2(blocks, block_count, inputs[token]);
        }
        return;
    }

    __m256 accumulators[5];
    for (std::size_t token = 0; token < input_count; ++token) {
        accumulators[token] = _mm256_setzero_ps();
        outputs[token] = 0.0F;
    }
    for (std::size_t index = 0; index < block_count; ++index) {
        const IQ1SBlock &block = blocks[index];
        const float super_scale = fp16_to_fp32(block.d);
        for (std::size_t sub = 0; sub < kBlockWeights / 32U; ++sub) {
            static constexpr float offsets[] = {kIq1sDelta, -kIq1sDelta};
            const GridSubBlock fields(block, sub);
            const float factor = super_scale * static_cast<float>(fields.multiplier());
            const __m256 scale = _mm256_set1_ps(factor);
            const __m256 delta = _mm256_set1_ps(offsets[fields.sign()]);
            for (std::size_t group = 0; group < 4U; ++group) {
                const __m256i integers = _mm256_cvtepi8_epi32(fields.load(group));
                const __m256 grid = _mm256_cvtepi32_ps(integers);
                const __m256 weights = _mm256_mul_ps(scale, _mm256_add_ps(grid, delta));
                const std::size_t offset = index * kBlockWeights + sub * 32U + group * kGroupWeights;
                for (std::size_t token = 0; token < input_count; ++token) {
                    const __m256 values = _mm256_loadu_ps(inputs[token] + offset);
                    accumulators[token] = _mm256_fmadd_ps(values, weights, accumulators[token]);
                }
            }
        }
    }
    for (std::size_t token = 0; token < input_count; ++token) {
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, accumulators[token]);
        float sum = 0.0F;
        for (const float lane : lanes) sum += lane;
        outputs[token] = sum;
    }
}

void quantize_activations_avx2(const float *input, std::size_t block_count,
                               Int8ActivationBlock *output) noexcept {
    const __m256 absolute_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (std::size_t block = 0; block < block_count; ++block) {
        const float *source = input + block * kActivationBlockWeights;
        __m256 maximum = _mm256_setzero_ps();
        for (std::size_t index = 0; index < kActivationBlockWeights; index += 8U) {
            const __m256 values = _mm256_loadu_ps(source + index);
            maximum = _mm256_max_ps(maximum, _mm256_and_ps(values, absolute_mask));
        }
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, maximum);
        float max_value = 0.0F;
        for (float lane : lanes) {
            max_value = std::max(max_value, lane);
        }
        quantize_with_maximum(source, max_value, output[block]);
    }
}

} // namespace iq1s_moe
