// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace avx_q4k_moe {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_tokens = 8;

// Native little-endian Q4_K. Each byte encodes positions j and j+32
// in one of four consecutive groups of 64 weights.
struct BlockQ4K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qs[128];
};
static_assert(std::is_trivially_copyable_v<BlockQ4K> && sizeof(BlockQ4K) == 144);
static_assert(offsetof(BlockQ4K, d) == 0 && offsetof(BlockQ4K, dmin) == 2 &&
              offsetof(BlockQ4K, scales) == 4 && offsetof(BlockQ4K, qs) == 16);

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[16]; // Sum of each consecutive group of 16 signed bytes.
};
static_assert(sizeof(BlockQ8K) == 292 && offsetof(BlockQ8K, qs) == 4 &&
              offsetof(BlockQ8K, bsums) == 260);

struct ScalesMins {
    std::uint8_t scales[8];
    std::uint8_t mins[8];
};

[[nodiscard]] ScalesMins unpack_scales_mins(const BlockQ4K& block) noexcept;
void pack_scales_mins(BlockQ4K& block, const ScalesMins& values) noexcept;
// The fixture encoder accepts finite weights in [-65504, 65504].
[[nodiscard]] BlockQ4K quantize_q4k(std::span<const float, QK_K> weights) noexcept;
void dequantize_q4k(const BlockQ4K& block, std::span<float, QK_K> out) noexcept;
void quantize_q8k(std::span<const float, QK_K> input, BlockQ8K& out) noexcept;

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };
enum class Status { Ok, InvalidArgument, InsufficientScratch, UnsupportedBackend };

[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool available(Backend backend) noexcept;

// Quantize one or more complete 256-element blocks into caller-provided storage.
[[nodiscard]] Status quantize_q8k(std::span<const float> input, std::span<BlockQ8K> output,
                                  Backend backend = Backend::Auto) noexcept;

// Non-owning. Both the accessible extent and row pitch are in 144-byte blocks.
// The last row does not need trailing padding.
struct MatrixView {
    const BlockQ4K* data = nullptr;
    std::size_t block_count = 0;
    std::size_t row_stride = 0;

    [[nodiscard]] bool valid(std::size_t rows, std::size_t cols) const noexcept;
};

struct ExpertView {
    std::size_t hidden_dim = 0;
    std::size_t inter_dim = 0;
    MatrixView gate; // [inter_dim, hidden_dim]
    MatrixView up;   // [inter_dim, hidden_dim]
    MatrixView down; // [hidden_dim, inter_dim]

    [[nodiscard]] bool valid() const noexcept;
};

// Independent FP32 oracle for a single token. Input and output must be disjoint.
[[nodiscard]] Status gemv_reference(MatrixView weights, std::size_t rows, std::size_t cols,
                                    std::span<const float> input, std::span<float> output) noexcept;

// Computes input[M, cols/256 blocks] * weights[rows, cols]^T into output[M, rows].
// Activations are contiguous and token-major throughout the public API.
[[nodiscard]] Status matmul_q8k(MatrixView weights, std::size_t rows, std::size_t cols,
                                std::size_t tokens, std::span<const BlockQ8K> input,
                                std::span<float> output, Backend backend = Backend::Auto) noexcept;

// Includes alignment slack for any byte address. Returns zero on invalid sizes.
[[nodiscard]] std::size_t scratch_bytes(std::size_t hidden_dim, std::size_t inter_dim,
                                        std::size_t tokens) noexcept;

// Input and output [tokens, hidden_dim] may coincide. Scratch must be writable,
// disjoint from all other buffers and private to this invocation.
[[nodiscard]] Status forward(const ExpertView& expert, std::size_t tokens,
                             std::span<const float> input, std::span<float> output,
                             std::span<std::byte> scratch, Backend backend = Backend::Auto) noexcept;

} // namespace avx_q4k_moe
