// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace mxfp4 {

inline constexpr std::size_t block_size = 32;

struct BlockMXFP4 {
    std::uint8_t e8m0;
    std::uint8_t qs[16];  // Element 2i in the low nibble, 2i+1 in the high nibble.
};
static_assert(sizeof(BlockMXFP4) == 17);
static_assert(offsetof(BlockMXFP4, qs) == 1);

// Contiguous, row-major weights. Each row holds cols / 32 complete blocks.
struct MatrixViewMXFP4 {
    std::span<const BlockMXFP4> blocks;
    std::size_t rows;
    std::size_t cols;
};

enum class Backend { Auto, Scalar, AVX2 };
[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool backend_available(Backend backend) noexcept;

// Supply exact extents and disjoint input/output storage. Invalid dimensions or
// an unavailable explicit backend throw std::invalid_argument.
void quantize_fp32_to_mxfp4(std::span<const float> src, std::span<BlockMXFP4> dst,
                            Backend backend = Backend::Auto);
void dequantize_mxfp4_to_fp32(std::span<const BlockMXFP4> src, std::span<float> dst,
                              Backend backend = Backend::Auto);
[[nodiscard]] float dot_mxfp4_fp32(std::span<const BlockMXFP4> weights,
                                   std::span<const float> x, Backend backend = Backend::Auto);

// Y[m, rows] = X[m, cols] * transpose(weights), all row-major, 1 <= m <= 16.
void gemv_mxfp4_fp32(MatrixViewMXFP4 weights, std::span<const float> x, std::span<float> y,
                      std::size_t m, Backend backend = Backend::Auto);

}  // namespace mxfp4
