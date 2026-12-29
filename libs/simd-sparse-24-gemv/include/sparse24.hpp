// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace sparse24 {

enum class Backend { Auto, Scalar, AVX2 };
enum class Status { Ok, InvalidShape, BufferTooSmall, InvalidMetadata, UnsupportedBackend };

struct Shape {
    std::size_t rows;
    std::size_t cols;
};

struct Storage {
    std::size_t weights;   // Number of float or uint16_t elements
    std::size_t metadata;  // Number of bytes
};

// Returns {0, 0} for zero dimensions, cols not divisible by 4, or rows*cols overflow.
[[nodiscard]] Storage compressed_size(Shape shape) noexcept;
[[nodiscard]] bool avx2_available() noexcept;

// All spans are caller-owned. Writable regions must not overlap any other region.
// Inputs and outputs use row-major dense layout. Each group keeps two positions
// in column order, with equal magnitudes favoring the lower column.
// FP16 spans contain IEEE binary16 bits. No floating-point conversion is needed.
[[nodiscard]] Status compress_24_f32(
    Shape shape, std::span<const float> dense, std::span<float> weights,
    std::span<std::uint8_t> metadata, Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Status decompress_24_f32(
    Shape shape, std::span<const float> weights, std::span<const std::uint8_t> metadata,
    std::span<float> dense, Backend backend = Backend::Auto) noexcept;

[[nodiscard]] Status compress_24_f16(
    Shape shape, std::span<const std::uint16_t> dense, std::span<std::uint16_t> weights,
    std::span<std::uint8_t> metadata, Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Status decompress_24_f16(
    Shape shape, std::span<const std::uint16_t> weights, std::span<const std::uint8_t> metadata,
    std::span<std::uint16_t> dense, Backend backend = Backend::Auto) noexcept;

// Y[m, rows] = X[m, cols] * transpose(W[rows, cols]), for m in [1, 8].
// For finite inputs, each dot product uses increasing-column fused multiply-adds.
// All metadata is checked before writing any output.
[[nodiscard]] Status gemv_sparse_24_f32(
    Shape shape, std::size_t m, std::span<const float> weights,
    std::span<const std::uint8_t> metadata, std::span<const float> x, std::span<float> y,
    Backend backend = Backend::Auto) noexcept;

} // namespace sparse24
