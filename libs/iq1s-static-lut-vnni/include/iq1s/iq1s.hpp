// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace iq1s {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_tokens = 8;

struct BlockIQ1S {
    std::uint16_t d;
    std::uint8_t qs[32];
    std::uint16_t qh[8];
};
static_assert(sizeof(BlockIQ1S) == 50);
static_assert(offsetof(BlockIQ1S, qs) == 2 && offsetof(BlockIQ1S, qh) == 34);

struct BlockQ8K {
    float d;
    std::int8_t qs[256];
    std::int16_t bsums[16];
};
static_assert(sizeof(BlockQ8K) == 292);
static_assert(offsetof(BlockQ8K, qs) == 4 && offsetof(BlockQ8K, bsums) == 260);

struct Subblock {
    std::array<std::uint16_t, 4> indices; // 0..2047, in decoding order
    std::uint8_t scale;                   // 0..7 represents 1, 3, ..., 15
    bool negative_delta;
};

bool pack_iq1s(float d, const std::array<Subblock, 8>& parts, BlockIQ1S& result) noexcept;
bool quantize_iq1s(std::span<const float, QK_K> weights, BlockIQ1S& result) noexcept;
void dequantize(const BlockIQ1S& block, std::span<float, QK_K> result) noexcept;
// A nonfinite activation or a scale that underflows produces a zero block.
void quantize_q8_k(std::span<const float, QK_K> x, BlockQ8K& result) noexcept;

struct MatrixView {
    std::span<const BlockIQ1S> blocks;
    std::size_t rows;
    std::size_t cols;
    [[nodiscard]] bool valid() const noexcept;
};

struct ExpertView {
    MatrixView gate, up, down;
    [[nodiscard]] bool valid() const noexcept;
};

enum class Kernel {
    AVX2_Baseline,
    AVX2_StaticLutDeferred,
    AVX_VNNI_Baseline,
    AVX_VNNI_StaticLutDeferred,
};

enum class Status {
    ok, invalid_view, invalid_shape, insufficient_scratch, unsupported_kernel
};

[[nodiscard]] bool supported(Kernel kernel) noexcept;
[[nodiscard]] const char* name(Kernel kernel) noexcept;

// All batches are token-major. Input and output spans must be disjoint.
[[nodiscard]] Status gemv_fp32(MatrixView matrix, std::size_t m,
                              std::span<const float> x, std::span<float> y) noexcept;
[[nodiscard]] Status gemv_q8(MatrixView matrix, std::size_t m,
                            std::span<const BlockQ8K> x, std::span<float> y,
                            Kernel kernel) noexcept;

// Number of bytes including alignment slack. Returns 0 on invalid dimensions.
[[nodiscard]] std::size_t scratch_bytes(ExpertView expert, std::size_t m) noexcept;

// Implements down(SiLU(gate(x)) * up(x)). Scratch must be disjoint from all spans.
[[nodiscard]] Status forward(ExpertView expert, std::size_t m, std::span<const float> x,
                             std::span<float> y, std::span<std::byte> scratch,
                             Kernel kernel) noexcept;
[[nodiscard]] Status forward_fp32(ExpertView expert, std::size_t m,
                                  std::span<const float> x, std::span<float> y,
                                  std::span<std::byte> scratch) noexcept;
} // namespace iq1s
