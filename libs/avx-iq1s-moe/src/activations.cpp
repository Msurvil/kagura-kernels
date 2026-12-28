// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "iq1s_moe/activations.hpp"
#include "simd_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace iq1s_moe {
namespace {

void quantize_one(const float *input, Int8ActivationBlock &output) noexcept {
    float maximum = 0.0F;
    for (std::size_t index = 0; index < kActivationBlockWeights; ++index) {
        maximum = std::max(maximum, std::fabs(input[index]));
    }
    quantize_with_maximum(input, maximum, output);
}

} // namespace

void quantize_with_maximum(const float *input, float maximum, Int8ActivationBlock &output) noexcept {
    output.scale = std::isfinite(maximum) ? maximum / 127.0F : 0.0F;
    output.sum = 0.0F;
    if (output.scale == 0.0F) {
        output.values.fill(0);
        return;
    }
    const float inverse = 1.0F / output.scale;
    for (std::size_t index = 0; index < kActivationBlockWeights; ++index) {
        const float scaled = std::isfinite(inverse) ? input[index] * inverse : input[index] / output.scale;
        const float clipped = std::isfinite(scaled) ? std::clamp(std::round(scaled), -127.0F, 127.0F) : 0.0F;
        output.values[index] = static_cast<std::int8_t>(clipped);
        output.sum += static_cast<float>(output.values[index]);
    }
}

void quantize_activations(std::span<const float> input, std::size_t rows,
                          std::size_t columns, std::span<Int8ActivationBlock> output,
                          bool use_avx2) noexcept {
    if (columns == 0U || columns % kActivationBlockWeights != 0U || input.size() / columns < rows ||
        output.size() / (columns / kActivationBlockWeights) < rows) {
        return;
    }
    const std::size_t blocks_per_row = columns / kActivationBlockWeights;
    for (std::size_t row = 0; row < rows; ++row) {
        const float *source = input.data() + row * columns;
        Int8ActivationBlock *destination = output.data() + row * blocks_per_row;
        if (use_avx2) {
            quantize_activations_avx2(source, blocks_per_row, destination);
        } else {
            for (std::size_t block = 0; block < blocks_per_row; ++block) {
                quantize_one(source + block * kActivationBlockWeights, destination[block]);
            }
        }
    }
}

void quantize_activations_bf16(std::span<const std::uint16_t> input, std::size_t rows,
                               std::size_t columns, std::span<Int8ActivationBlock> output,
                               bool use_avx2) noexcept {
    if (columns == 0U || columns % kActivationBlockWeights != 0U || input.size() / columns < rows ||
        output.size() / (columns / kActivationBlockWeights) < rows) {
        return;
    }
    const std::size_t blocks_per_row = columns / kActivationBlockWeights;
    for (std::size_t row = 0; row < rows; ++row) {
        const std::uint16_t *source = input.data() + row * columns;
        Int8ActivationBlock *destination = output.data() + row * blocks_per_row;
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            alignas(32) float converted[kActivationBlockWeights];
            for (std::size_t index = 0; index < kActivationBlockWeights; ++index) {
                converted[index] = bf16_to_fp32(source[block * kActivationBlockWeights + index]);
            }
            if (use_avx2) {
                quantize_activations_avx2(converted, 1U, destination + block);
            } else {
                quantize_one(converted, destination[block]);
            }
        }
    }
}

} // namespace iq1s_moe
