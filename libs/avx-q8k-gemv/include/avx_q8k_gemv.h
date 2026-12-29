// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace q8k {

inline constexpr std::size_t QK_K = 256;

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[QK_K / 16];
};

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::is_standard_layout_v<BlockQ8K> && std::is_trivially_copyable_v<BlockQ8K>);
static_assert(sizeof(BlockQ8K) == 292 && offsetof(BlockQ8K, qs) == 4 &&
              offsetof(BlockQ8K, bsums) == 260);

// Row-major, non-owning. cols counts elements and must be a multiple of QK_K.
// Zero stride means tightly packed rows.
struct MatrixViewQ8K {
    const BlockQ8K* data;
    std::size_t rows;
    std::size_t cols;
    std::size_t stride_blocks = 0;

    [[nodiscard]] constexpr const BlockQ8K* row(std::size_t index) const noexcept {
        return data + index * (stride_blocks ? stride_blocks : cols / QK_K);
    }
};

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };

// Availability includes compiler support and OS support for saving YMM state.
// Auto and unavailable requests select the fastest available implementation.
[[nodiscard]] bool is_supported(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;

// Buffer lengths are in 256-element blocks. Buffers must not overlap.
// Quantization uses absmax/127 and nearest-even rounding in the default FP environment.
// Non-finite samples are treated as zero. AVXVNNI shares the AVX2 quantizer.
void quantize_q8k(const float* src, BlockQ8K* dst, std::size_t blocks,
                  Backend backend = Backend::Auto) noexcept;
void dequantize_q8k(const BlockQ8K* src, float* dst, std::size_t blocks) noexcept;

// Both operands must have correct bsums. The integer dot excludes both scales.
[[nodiscard]] std::int32_t dot_q8k_q8k_integer(const BlockQ8K& a, const BlockQ8K& b,
                                              Backend backend = Backend::Auto) noexcept;
[[nodiscard]] float dot_q8k_q8k(const BlockQ8K* a, const BlockQ8K* b, std::size_t blocks,
                                Backend backend = Backend::Auto) noexcept;

// out[M,N] = inputs[M,K] * transpose(weights[N,K]). 1 <= M <= 16.
// out_stride counts floats (zero means N). Output must not alias either input.
// Null pointers, invalid dimensions or strides return false before any writes.
[[nodiscard]] bool gemm_q8k_f32(MatrixViewQ8K weights, MatrixViewQ8K inputs, float* out,
                                std::size_t out_stride = 0,
                                Backend backend = Backend::Auto) noexcept;

} // namespace q8k
