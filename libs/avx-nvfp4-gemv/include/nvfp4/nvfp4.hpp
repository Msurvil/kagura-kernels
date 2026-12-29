// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace nvfp4 {

inline constexpr std::size_t block_size = 16;

struct BlockNVFP4 {
    std::uint8_t scale_e4m3;
    std::uint8_t qs[8];  // Element 2*i occupies the low nibble of qs[i].
};

static_assert(sizeof(BlockNVFP4) == 9);
static_assert(alignof(BlockNVFP4) == 1 && offsetof(BlockNVFP4, qs) == 1);

struct MatrixViewNVFP4 {
    std::span<const BlockNVFP4> blocks;
    std::size_t rows;
    std::size_t cols;  // Dense row-major, a multiple of 16.
    float global_scale;
};

enum class Backend { Auto, Scalar, AVX2 };

// A request for an unavailable backend falls back to Scalar.
[[nodiscard]] Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

// Round to nearest, ties to even. Saturate overflows. E4M3fn helpers also
// support signed inputs, but encoded blocks only use local scales 0..126.
[[nodiscard]] float e2m1_to_fp32(std::uint8_t nibble) noexcept;
[[nodiscard]] std::uint8_t fp32_to_e2m1(float value) noexcept;
[[nodiscard]] float e4m3_to_fp32(std::uint8_t bits) noexcept;
[[nodiscard]] std::uint8_t fp32_to_e4m3(float value) noexcept;

// Buffers must be disjoint and sized exactly. Invalid sizes, nonfinite
// quantizer input and nonpositive or nonfinite global scales throw
// std::invalid_argument. The quantizer returns one scale for the entire span.
[[nodiscard]] float quantize_fp32_to_nvfp4(std::span<const float> src,
                                          std::span<BlockNVFP4> dst,
                                          Backend backend = Backend::Auto);
void dequantize_nvfp4_to_fp32(std::span<const BlockNVFP4> src, float global_scale,
                              std::span<float> dst, Backend backend = Backend::Auto);
[[nodiscard]] float dot_nvfp4_fp32(std::span<const BlockNVFP4> weights, float global_scale,
                                   std::span<const float> x, Backend backend = Backend::Auto);

// y[m, rows] = x[m, cols] * transpose(weights), all tensors row-major.
void gemv_nvfp4_fp32(MatrixViewNVFP4 weights, std::span<const float> x,
                     std::span<float> y, std::size_t m, Backend backend = Backend::Auto);

}  // namespace nvfp4
