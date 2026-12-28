// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace iq1s_moe {

inline constexpr std::size_t kActivationBlockWeights = 256;
struct alignas(32) Int8ActivationBlock {
    std::array<std::int8_t, kActivationBlockWeights> values{};
    float scale = 0.0F;
    float sum = 0.0F;
};
static_assert(sizeof(Int8ActivationBlock) % 32U == 0U, "activation blocks need SIMD alignment");
static_assert(alignof(Int8ActivationBlock) == 32U, "activation block alignment changed");

// Converts row-major FP32 activations to signed int8 blocks. Storage is caller
// owned and must contain rows * columns / 256 blocks. The AVX2 implementation
// is selected only when use_avx2 is true and the caller has checked CPUID.
void quantize_activations(std::span<const float> input, std::size_t rows,
                          std::size_t columns, std::span<Int8ActivationBlock> output,
                          bool use_avx2) noexcept;
void quantize_activations_bf16(std::span<const std::uint16_t> input, std::size_t rows,
                               std::size_t columns, std::span<Int8ActivationBlock> output,
                               bool use_avx2) noexcept;

} // namespace iq1s_moe
