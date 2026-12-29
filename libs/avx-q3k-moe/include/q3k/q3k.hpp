// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace q3k {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_tokens = 8;

struct BlockQ3K {
    std::uint8_t hmask[32];
    std::uint8_t qs[64];
    std::uint8_t scales[12];
    std::uint16_t d; // IEEE binary16 bits
};
static_assert(std::is_trivially_copyable_v<BlockQ3K> && sizeof(BlockQ3K) == 110);
static_assert(offsetof(BlockQ3K, d) == 108);

struct BlockQ8K {
    float d;
    std::int8_t qs[256];
    std::int16_t bsums[16]; // sums of each consecutive 16 codes
};
static_assert(sizeof(BlockQ8K) == 292);

// Rows contain cols / 256 consecutive blocks. Byte addresses and strides may
// be unaligned. The span must cover the last row, excluding trailing padding.
struct MatrixView {
    std::span<const std::byte> data;
    std::size_t rows{};
    std::size_t cols{};
    std::size_t stride_bytes{};
    [[nodiscard]] bool valid() const noexcept;
};

struct ExpertView {
    MatrixView gate, up; // [I,H]
    MatrixView down;     // [H,I]
    [[nodiscard]] bool valid() const noexcept;
};

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };
[[nodiscard]] bool backend_available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;

// Codes are in logical order. The respective signed ranges are [-4,3] and [-32,31].
[[nodiscard]] bool pack_q3k(std::span<const std::int8_t, QK_K> codes,
                            std::span<const std::int8_t, 16> scales,
                            std::uint16_t d, BlockQ3K& out) noexcept;

// Quantizers take complete blocks of finite floats. Q3_K requires |x| <= 128*65504.
// Destination spans may be larger than needed. Use disjoint buffers.
[[nodiscard]] bool quantize_q3k(std::span<const float> x, std::span<BlockQ3K> out) noexcept;
[[nodiscard]] bool dequantize_q3k(std::span<const BlockQ3K> x, std::span<float> out) noexcept;
[[nodiscard]] bool quantize_q8k(std::span<const float> x, std::span<BlockQ8K> out) noexcept;

// Single-token FP32 reference (no activation quantization).
[[nodiscard]] bool gemv_f32(MatrixView w, std::span<const float> x,
                            std::span<float> y) noexcept;

// Token-major contiguous x [m, cols/256] and y [m, rows]. An unavailable
// explicit backend, invalid dimensions or insufficient space return false.
[[nodiscard]] bool matvec(MatrixView w, std::size_t m, std::span<const BlockQ8K> x,
                          std::span<float> y, Backend backend = Backend::Auto) noexcept;

// Returns zero for invalid dimensions. Any scratch base alignment is accepted.
[[nodiscard]] std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept;

// y = down(SiLU(gate(x)) * up(x)). Both x and y are contiguous [m,H].
// Weights and scratch remain caller-owned. No allocations or worker threads.
[[nodiscard]] bool forward(const ExpertView& expert, std::size_t m,
                           std::span<const float> x, std::span<float> y,
                           std::span<std::byte> scratch,
                           Backend backend = Backend::Auto) noexcept;

} // namespace q3k
