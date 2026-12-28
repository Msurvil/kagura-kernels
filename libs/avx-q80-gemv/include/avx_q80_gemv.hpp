// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace q80 {

inline constexpr std::size_t QK8_0 = 32;

struct BlockQ8_0 {
    std::uint16_t d;  // IEEE 754 binary16 bits
    std::int8_t qs[QK8_0];
};
static_assert(sizeof(BlockQ8_0) == 34 && offsetof(BlockQ8_0, qs) == 2);
static_assert(std::is_trivially_copyable_v<BlockQ8_0>);

struct MatrixViewQ8_0 {
    const BlockQ8_0* data;
    std::size_t rows;
    std::size_t cols;    // logical values per row, a multiple of QK8_0
    std::size_t stride;  // blocks between consecutive row starts
};

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };

[[nodiscard]] bool available(Backend backend) noexcept;
// Auto selects the fastest available ISA. Unavailable explicit choices use Scalar.
[[nodiscard]] Backend resolve(Backend backend = Backend::Auto) noexcept;
[[nodiscard]] const char* name(Backend backend) noexcept;

// Caller owns all storage. Input and output must be disjoint. count is in
// floats and must be a multiple of 32. On failure, discard the output.
[[nodiscard]] bool quantize_q8_0(const float* src, std::size_t count, BlockQ8_0* dst,
                                 Backend backend = Backend::Auto) noexcept;
[[nodiscard]] bool dequantize_q8_0(const BlockQ8_0* src, std::size_t count, float* dst) noexcept;

// Integer dot ignores scales and accepts the full signed byte range.
[[nodiscard]] std::int32_t dot_block_q8_0(const BlockQ8_0& w, const BlockQ8_0& x,
                                         Backend backend = Backend::Auto) noexcept;
// Each input must contain at least blocks contiguous blocks.
[[nodiscard]] float dot_q8_0_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, std::size_t blocks,
                                 Backend backend = Backend::Auto) noexcept;

// Y = X * W^T. X has 1..16 rows. For each batch row m, write W.rows floats
// at y + m * y_stride. Invalid shapes, strides or pointers return false.
[[nodiscard]] bool gemm_q8_0_f32(MatrixViewQ8_0 w, MatrixViewQ8_0 x, float* y,
                                 std::size_t y_stride, Backend backend = Backend::Auto) noexcept;

}  // namespace q80
