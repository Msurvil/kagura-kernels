// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace avxq {

inline constexpr std::size_t QK = 32;
inline constexpr std::size_t max_batch = 16;

// d holds IEEE binary16 bits. Byte i holds the low bits of weights i and i+16
// in its low and high nibbles. Bit i of the little-endian qh field is bit 4.
struct BlockQ4_0 {
    std::uint16_t d;
    std::uint8_t qs[16];
};
struct BlockQ5_0 {
    std::uint16_t d;
    std::uint8_t qh[4];
    std::uint8_t qs[16];
};
struct BlockQ8_0 {
    std::uint16_t d;
    std::int8_t qs[32];
};

static_assert(sizeof(BlockQ4_0) == 18 && offsetof(BlockQ4_0, qs) == 2);
static_assert(sizeof(BlockQ5_0) == 22 && offsetof(BlockQ5_0, qh) == 2 &&
              offsetof(BlockQ5_0, qs) == 6);
static_assert(sizeof(BlockQ8_0) == 34 && offsetof(BlockQ8_0, qs) == 2);
static_assert(std::is_trivially_copyable_v<BlockQ4_0> &&
              std::is_trivially_copyable_v<BlockQ5_0> &&
              std::is_trivially_copyable_v<BlockQ8_0>);

template<class Block>
struct MatrixView {
    std::span<const Block> blocks;
    std::size_t rows;
    std::size_t cols; // logical weights per row, a multiple of QK
};
using MatrixViewQ4_0 = MatrixView<BlockQ4_0>;
using MatrixViewQ5_0 = MatrixView<BlockQ5_0>;

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };
enum class Status { Ok, InvalidShape, BufferTooSmall, UnsupportedBackend };

[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool backend_available(Backend backend) noexcept;

// Quantizers accept finite FP32 input within the binary16 finite range.
[[nodiscard]] BlockQ4_0 quantize_q4_0(std::span<const float, QK> x) noexcept;
[[nodiscard]] BlockQ5_0 quantize_q5_0(std::span<const float, QK> x) noexcept;
[[nodiscard]] BlockQ8_0 quantize_q8_0(std::span<const float, QK> x) noexcept;
[[nodiscard]] Status quantize_q8_0(std::span<const float> x,
                                   std::span<BlockQ8_0> scratch) noexcept;
void dequantize(const BlockQ4_0& block, std::span<float, QK> out) noexcept;
void dequantize(const BlockQ5_0& block, std::span<float, QK> out) noexcept;
void dequantize(const BlockQ8_0& block, std::span<float, QK> out) noexcept;

// Row-major y[m, rows] = x[m, cols] * transpose(w[rows, cols]).
// All output buffers must be disjoint from inputs. m must be in [1, 16].
[[nodiscard]] Status gemm(MatrixViewQ4_0 w, std::span<const BlockQ8_0> x,
                          std::span<float> y, std::size_t m,
                          Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Status gemm(MatrixViewQ5_0 w, std::span<const BlockQ8_0> x,
                          std::span<float> y, std::size_t m,
                          Backend backend = Backend::Auto) noexcept;

template<class Block>
[[nodiscard]] inline Status gemv(MatrixView<Block> w, std::span<const BlockQ8_0> x,
                                 std::span<float> y, Backend backend = Backend::Auto) noexcept {
    return gemm(w, x, y, 1, backend);
}

} // namespace avxq
