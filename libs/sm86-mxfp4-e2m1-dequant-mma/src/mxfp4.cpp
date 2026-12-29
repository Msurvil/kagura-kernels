#include "mxfp4/mxfp4.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mxfp4 {
namespace {

bool product_fits(const std::size_t left, const std::size_t right) noexcept {
  return right == 0U || left <= std::numeric_limits<std::size_t>::max() / right;
}

std::uint8_t exponent_for_max(const float maximum) noexcept {
  if (!(maximum > 0.0F) || !std::isfinite(maximum)) {
    return maximum > 0.0F ? 255U : 0U;
  }
  // A power-of-two scale whose top representable value is at least maximum.
  const double target = static_cast<double>(maximum) / 6.0;
  int exponent = static_cast<int>(std::ceil(std::log2(target))) + 127;
  exponent = std::clamp(exponent, 0, 255);
  return static_cast<std::uint8_t>(exponent);
}

std::uint8_t quantize_code(const float value, const float scale) noexcept {
  if (!(value != 0.0F) || !(scale > 0.0F) || !std::isfinite(value)) {
    return 0U;
  }
  const float magnitude = std::min(std::fabs(value / scale), 6.0F);
  std::uint8_t best = 0U;
  float best_error = std::numeric_limits<float>::infinity();
  for (std::uint8_t code = 0; code < 8U; ++code) {
    const float error = std::fabs(magnitude - kE2M1Magnitude[code]);
    if (error < best_error) {
      best_error = error;
      best = code;
    }
  }
  return static_cast<std::uint8_t>(best | (value < 0.0F ? 0x8U : 0U));
}

std::uint32_t float_bits(const float value) noexcept {
  return std::bit_cast<std::uint32_t>(value);
}

float bits_float(const std::uint32_t value) noexcept {
  return std::bit_cast<float>(value);
}

} // namespace

FloatBlock dequantize_block(const BlockMXFP4& block) noexcept {
  FloatBlock result{};
  for (std::size_t i = 0; i < kBlockValues; ++i) {
    result[i] = decode_value(block, i);
  }
  return result;
}

void quantize_block(const std::span<const float, kBlockValues> values,
                    BlockMXFP4& block) noexcept {
  float maximum = 0.0F;
  for (const float value : values) {
    if (std::isfinite(value)) {
      maximum = std::max(maximum, std::fabs(value));
    }
  }
  block.scale = exponent_for_max(maximum);
  const float scale = e8m0_to_scale(block.scale);
  for (std::size_t byte = 0; byte < 16U; ++byte) {
    const std::uint8_t lo = quantize_code(values[2U * byte], scale);
    const std::uint8_t hi = quantize_code(values[2U * byte + 1U], scale);
    block.data[byte] = static_cast<std::uint8_t>(lo | (hi << 4U));
  }
}

BlockMXFP4 quantize_block(const std::span<const float, kBlockValues> values) noexcept {
  BlockMXFP4 result{};
  quantize_block(values, result);
  return result;
}

std::vector<BlockMXFP4> quantize_matrix(const std::span<const float> values,
                                        const std::size_t rows,
                                        const std::size_t cols) {
  if (cols == 0U || cols % kBlockValues != 0U || !product_fits(rows, cols) ||
      values.size() != rows * cols) {
    throw std::invalid_argument("MXFP4 matrices require a nonzero column count divisible by 32");
  }
  std::vector<BlockMXFP4> result(rows * (cols / kBlockValues));
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t block = 0; block < cols / kBlockValues; ++block) {
      const auto input = values.subspan(row * cols + block * kBlockValues, kBlockValues);
      quantize_block(std::span<const float, kBlockValues>(input.data(), kBlockValues),
                     result[row * (cols / kBlockValues) + block]);
    }
  }
  return result;
}

std::vector<float> dequantize_matrix(const std::span<const BlockMXFP4> blocks,
                                     const std::size_t rows,
                                     const std::size_t cols) {
  if (cols == 0U || cols % kBlockValues != 0U || !product_fits(rows, cols) ||
      !product_fits(rows, cols / kBlockValues) ||
      blocks.size() != rows * (cols / kBlockValues)) {
    throw std::invalid_argument("MXFP4 matrices require a block-aligned column count");
  }
  std::vector<float> result(rows * cols);
  dequantize_matrix(blocks, rows, cols, result);
  return result;
}

void dequantize_matrix(const std::span<const BlockMXFP4> blocks,
                       const std::size_t rows,
                       const std::size_t cols,
                       const std::span<float> values) noexcept {
  if (cols == 0U || cols % kBlockValues != 0U ||
      !product_fits(rows, cols) || !product_fits(rows, cols / kBlockValues) ||
      blocks.size() < rows * (cols / kBlockValues) || values.size() < rows * cols) {
    return;
  }
  const std::size_t blocks_per_row = cols / kBlockValues;
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t block = 0; block < blocks_per_row; ++block) {
      for (std::size_t k = 0; k < kBlockValues; ++k) {
        values[row * cols + block * kBlockValues + k] =
            decode_value(blocks[row * blocks_per_row + block], k);
      }
    }
  }
}

void reference_gemv(const std::span<const float> activations,
                    const std::span<const BlockMXFP4> weights,
                    const std::size_t M,
                    const std::size_t H,
                    const std::size_t I,
                    const std::span<float> output) noexcept {
  const std::size_t blocks_per_row = I / kBlockValues;
  if (I == 0U || I % kBlockValues != 0U || !product_fits(M, I) ||
      !product_fits(H, blocks_per_row) || !product_fits(M, H) ||
      activations.size() < M * I || weights.size() < H * blocks_per_row ||
      output.size() < M * H) {
    return;
  }
  for (std::size_t m = 0; m < M; ++m) {
    for (std::size_t h = 0; h < H; ++h) {
      float sum = 0.0F;
      const auto* row = weights.data() + h * blocks_per_row;
      for (std::size_t block = 0; block < blocks_per_row; ++block) {
        for (std::size_t k = 0; k < kBlockValues; ++k) {
          sum += activations[m * I + block * kBlockValues + k] * decode_value(row[block], k);
        }
      }
      output[m * H + h] = sum;
    }
  }
}

void reference_gemm(const std::span<const float> activations,
                    const std::span<const BlockMXFP4> weights,
                    const std::size_t M,
                    const std::size_t H,
                    const std::size_t I,
                    const std::span<float> output) noexcept {
  reference_gemv(activations, weights, M, H, I, output);
}

std::uint16_t float_to_bf16(const float value) noexcept {
  const std::uint32_t bits = float_bits(value);
  const std::uint32_t rounding = 0x7fffU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}

float bf16_to_float(const std::uint16_t value) noexcept {
  return bits_float(static_cast<std::uint32_t>(value) << 16U);
}

std::uint16_t float_to_fp16(const float value) noexcept {
  const std::uint32_t bits = float_bits(value);
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  const int exponent = static_cast<int>((bits >> 23U) & 0xffU) - 127 + 15;
  const std::uint32_t mantissa = bits & 0x7fffffU;
  if (exponent <= 0) {
    if (exponent < -10) return static_cast<std::uint16_t>(sign);
    const std::uint32_t value_with_hidden = mantissa | 0x800000U;
    const int shift = 14 - exponent;
    return static_cast<std::uint16_t>(sign | ((value_with_hidden + (1U << (shift - 1))) >> shift));
  }
  if (exponent >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7c00U | (mantissa != 0U ? 0x0200U : 0U));
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent) << 10U) |
                                    ((mantissa + 0x1000U) >> 13U));
}

float fp16_to_float(const std::uint16_t value) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U) << 16U;
  const std::uint32_t exponent = (value >> 10U) & 0x1fU;
  const std::uint32_t mantissa = value & 0x3ffU;
  if (exponent == 0U) {
    if (mantissa == 0U) return bits_float(sign);
    float result = static_cast<float>(mantissa) / 1024.0F;
    result = std::ldexp(result, -14);
    return (sign != 0U) ? -result : result;
  }
  if (exponent == 31U) {
    return bits_float(sign | 0x7f800000U | (mantissa << 13U));
  }
  return bits_float(sign | ((exponent + 112U) << 23U) | (mantissa << 13U));
}

} // namespace mxfp4

