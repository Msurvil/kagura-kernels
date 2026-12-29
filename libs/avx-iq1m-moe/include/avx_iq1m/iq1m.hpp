// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace avx_iq1m {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_batch = 8;

struct BlockIQ1M {
    std::uint8_t qs[32];
    std::uint8_t qh[16];
    std::uint8_t scales[8];
};
static_assert(sizeof(BlockIQ1M) == 56 && alignof(BlockIQ1M) == 1);
static_assert(offsetof(BlockIQ1M, qh) == 32 && offsetof(BlockIQ1M, scales) == 48);

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[16];
};
static_assert(sizeof(BlockQ8K) == 292);

// Scale codes 0..7 represent odd multipliers 1..15. Bit i selects -1/8.
struct BlockCodes {
    std::uint16_t scale_f16;
    std::array<std::uint8_t, 16> scales;
    std::array<std::uint16_t, 32> indices;
    std::uint32_t negative_delta;
};

[[nodiscard]] bool pack_block(const BlockCodes& codes, BlockIQ1M& dst) noexcept;
[[nodiscard]] BlockCodes unpack_block(const BlockIQ1M& src) noexcept;
void dequantize(const BlockIQ1M& src, std::span<float, QK_K> dst) noexcept;
[[nodiscard]] bool quantize_block(std::span<const float, QK_K> src, BlockIQ1M& dst) noexcept;
[[nodiscard]] bool quantize_q8k(std::span<const float> src, std::span<BlockQ8K> dst) noexcept;

// Each row stores cols / 256 consecutive IQ1_M blocks. No alignment required.
struct MatrixView {
    std::span<const std::byte> bytes;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t stride_bytes = 0;

    [[nodiscard]] bool valid() const noexcept;
};

struct ExpertView {
    MatrixView gate; // [I, H]
    MatrixView up;   // [I, H]
    MatrixView down; // [H, I]

    [[nodiscard]] bool valid() const noexcept;
};

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };
[[nodiscard]] bool available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;

// One token, with FP32 inputs and accumulation (no Q8 rounding).
[[nodiscard]] bool gemv_fp32(MatrixView w, std::span<const float> x,
                             std::span<float> y) noexcept;

// Token-major contiguous inputs and outputs. x holds M * (cols / 256) blocks.
[[nodiscard]] bool matmul(MatrixView w, std::span<const BlockQ8K> x,
                          std::span<float> y, std::size_t m,
                          Backend backend = Backend::Auto) noexcept;

// Returns zero for invalid views, batches or unrepresentable workspace sizes.
[[nodiscard]] std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept;

// x and y each contain M * H floats. Scratch may start at any byte alignment.
// Keep scratch and output disjoint from other buffers. Reuse scratch between calls.
[[nodiscard]] bool forward(const ExpertView& expert, std::span<const float> x,
                           std::span<float> y, std::size_t m, std::span<std::byte> scratch,
                           Backend backend = Backend::Auto) noexcept;

} // namespace avx_iq1m
