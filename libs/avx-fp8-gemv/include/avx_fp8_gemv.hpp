// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace avx_fp8 {

enum class Backend { Auto, Scalar, AVX2 };

// AVX2 requires FMA and OS support for the full YMM register state.
[[nodiscard]] bool backend_available(Backend backend) noexcept;

struct MatrixViewFP8 {
    std::size_t rows{};
    std::size_t cols{};
    std::size_t block_rows{}; // 1 for per-channel
    std::size_t block_cols{}; // cols for per-channel
    std::span<const std::uint8_t> weights;
    std::span<const float> scales;

    [[nodiscard]] bool valid() const noexcept;
};

[[nodiscard]] float decode_e4m3fn(std::uint8_t code) noexcept;
// Nearest, ties to even. Overflows and infinities saturate to +/-448.
[[nodiscard]] std::uint8_t encode_e4m3fn(float value) noexcept;

// All buffers are contiguous, row-major, and supplied by the caller.
// Writable buffers must not overlap other buffers. False means no output
// was written (invalid shape, short buffers or unavailable backend).
[[nodiscard]] bool decode_e4m3fn(std::span<const std::uint8_t> codes,
                                 std::span<float> values,
                                 Backend backend = Backend::Auto) noexcept;

[[nodiscard]] bool quantize_per_channel(std::span<const float> source,
                                        std::size_t rows, std::size_t cols,
                                        std::span<std::uint8_t> weights,
                                        std::span<float> scales) noexcept;
[[nodiscard]] bool quantize_block_scaled(std::span<const float> source,
                                         std::size_t rows, std::size_t cols,
                                         std::size_t block_size,
                                         std::span<std::uint8_t> weights,
                                         std::span<float> scales) noexcept;

// Y[m,rows] = X[m,cols] * dequantize(W[rows,cols])^T, 1 <= m <= 16.
// A zero scale masks the entire row/block, including any NaNs in it.
[[nodiscard]] bool gemv_fp8_per_channel(const MatrixViewFP8& w,
                                        std::span<const float> x, std::span<float> y,
                                        std::size_t m = 1,
                                        Backend backend = Backend::Auto) noexcept;
[[nodiscard]] bool gemv_fp8_block_scaled(const MatrixViewFP8& w,
                                         std::span<const float> x, std::span<float> y,
                                         std::size_t m = 1,
                                         Backend backend = Backend::Auto) noexcept;

} // namespace avx_fp8
