#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "mxfp4/block.hpp"

namespace mxfp4 {

inline constexpr std::array<float, 8> kE2M1Magnitude = {
    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};

constexpr float e2m1_to_float(const std::uint8_t code) noexcept {
  const auto magnitude = kE2M1Magnitude[code & 0x7U];
  return (code & 0x8U) != 0U ? -magnitude : magnitude;
}

// E8M0 is an exponent-only format with value 2^(e-127). The two mathematical
// endpoints are represented as the nearest IEEE-754 float result.
constexpr float e8m0_to_scale(const std::uint8_t exponent) noexcept {
  if (exponent == 0U) {
    return std::bit_cast<float>(0x00400000U); // 2^-127, a subnormal float
  }
  if (exponent == 255U) {
    return std::bit_cast<float>(0x7f800000U); // 2^128 overflows binary32
  }
  return std::bit_cast<float>(static_cast<std::uint32_t>(exponent) << 23U);
}

constexpr std::uint8_t e2m1_code(const std::uint8_t packed, const std::size_t index) noexcept {
  return static_cast<std::uint8_t>((packed >> ((index & 1U) * 4U)) & 0x0fU);
}

constexpr float decode_value(const BlockMXFP4& block, const std::size_t index) noexcept {
  return e8m0_to_scale(block.scale) *
         e2m1_to_float(e2m1_code(block.data[index / 2U], index));
}

using FloatBlock = std::array<float, kBlockValues>;

FloatBlock dequantize_block(const BlockMXFP4& block) noexcept;
BlockMXFP4 quantize_block(std::span<const float, kBlockValues> values) noexcept;
void quantize_block(std::span<const float, kBlockValues> values, BlockMXFP4& block) noexcept;

std::vector<BlockMXFP4> quantize_matrix(std::span<const float> values,
                                        std::size_t rows,
                                        std::size_t cols);
std::vector<float> dequantize_matrix(std::span<const BlockMXFP4> blocks,
                                     std::size_t rows,
                                     std::size_t cols);
void dequantize_matrix(std::span<const BlockMXFP4> blocks,
                       std::size_t rows,
                       std::size_t cols,
                       std::span<float> values) noexcept;

// Matrix dimensions are [M,I] for activations, [H,I] for MXFP4 weights, and
// [M,H] for output. Weight rows are contiguous and each row has I/32 blocks.
void reference_gemv(std::span<const float> activations,
                    std::span<const BlockMXFP4> weights,
                    std::size_t M,
                    std::size_t H,
                    std::size_t I,
                    std::span<float> output) noexcept;

void reference_gemm(std::span<const float> activations,
                    std::span<const BlockMXFP4> weights,
                    std::size_t M,
                    std::size_t H,
                    std::size_t I,
                    std::span<float> output) noexcept;

std::uint16_t float_to_bf16(float value) noexcept;
float bf16_to_float(std::uint16_t value) noexcept;
std::uint16_t float_to_fp16(float value) noexcept;
float fp16_to_float(std::uint16_t value) noexcept;

} // namespace mxfp4

