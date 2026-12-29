// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace q2k {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_tokens = 8;

struct BlockQ2K {
    std::uint8_t scales[16];
    std::uint8_t qs[64];
    std::uint16_t d;
    std::uint16_t dmin;
};
static_assert(std::is_trivially_copyable_v<BlockQ2K> && sizeof(BlockQ2K) == 84);
static_assert(offsetof(BlockQ2K, scales) == 0 && offsetof(BlockQ2K, qs) == 16 &&
              offsetof(BlockQ2K, d) == 80 && offsetof(BlockQ2K, dmin) == 82);

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t sums[16];  // Signed sum of each consecutive group of 16 codes.
};
static_assert(sizeof(BlockQ8K) == 292);

enum class Status { ok, invalid_argument, insufficient_scratch, unsupported_backend, non_finite };
enum class Backend { Auto, Scalar, AVX2, AVXVNNI };

[[nodiscard]] bool available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;

// Rows are independent sequences of Q2_K blocks. Row padding and unaligned
// starting addresses are allowed. The owner keeps the backing bytes alive.
struct MatrixView {
    std::span<const std::byte> data;
    std::size_t rows{};
    std::size_t cols{};
    std::size_t row_stride_bytes{};

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] static MatrixView dense(std::span<const BlockQ2K> storage,
                                          std::size_t rows, std::size_t cols) noexcept;
};

struct ExpertView {
    MatrixView gate;  // I x H
    MatrixView up;    // I x H
    MatrixView down;  // H x I

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] std::size_t hidden_size() const noexcept { return gate.cols; }
    [[nodiscard]] std::size_t intermediate_size() const noexcept { return gate.rows; }
};

// Pack codes in logical weight order. Each scales byte contains min:scale.
// d and dmin are the binary16 bit patterns.
[[nodiscard]] Status pack_q2k(std::span<const std::uint8_t, QK_K> codes,
                              std::span<const std::uint8_t, 16> scales,
                              std::uint16_t d, std::uint16_t dmin, BlockQ2K& out) noexcept;

// Quantizers take a positive multiple of QK_K elements. Destination spans
// must have space for the entire result. All storage belongs to the caller.
[[nodiscard]] Status quantize_q2k(std::span<const float> input,
                                  std::span<BlockQ2K> out) noexcept;
[[nodiscard]] Status dequantize_q2k(std::span<const BlockQ2K> input,
                                    std::span<float> out) noexcept;
[[nodiscard]] Status quantize_q8k(std::span<const float> input,
                                  std::span<BlockQ8K> out) noexcept;

// Single FP32 vector, without activation quantization.
[[nodiscard]] Status gemv_f32(MatrixView weights, std::span<const float> input,
                              std::span<float> out) noexcept;

// Dense token-major activations and results. Compute out = input * weights^T.
[[nodiscard]] Status matmul(MatrixView weights, std::span<const BlockQ8K> input,
                            std::size_t tokens, std::span<float> out,
                            Backend backend = Backend::Auto) noexcept;

// Includes worst-case alignment padding. Zero indicates invalid dimensions.
[[nodiscard]] std::size_t scratch_bytes(ExpertView expert, std::size_t tokens) noexcept;

// out = down(SiLU(gate(input)) * up(input)). Input and out may coincide.
// Scratch must be disjoint from weights, input and out.
[[nodiscard]] Status forward(ExpertView expert, std::span<const float> input,
                             std::size_t tokens, std::span<float> out,
                             std::span<std::byte> scratch,
                             Backend backend = Backend::Auto) noexcept;

}  // namespace q2k
