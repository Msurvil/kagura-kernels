// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace iq2xxs {

inline constexpr std::size_t QK = 256;
inline constexpr std::size_t Q8_K = 32;
inline constexpr std::size_t max_batch = 8;

struct BlockIQ2XXS {
    std::uint16_t d;
    std::uint16_t qs[32];
};
static_assert(std::endian::native == std::endian::little);
static_assert(std::is_trivially_copyable_v<BlockIQ2XXS>);
static_assert(sizeof(BlockIQ2XXS) == 66 && alignof(BlockIQ2XXS) == 2);
static_assert(offsetof(BlockIQ2XXS, qs) == 2);

// One symmetric activation group. quantize_q8 emits values in [-127, 127].
struct BlockQ8 {
    std::int8_t qs[Q8_K];
    float d;
};
static_assert(sizeof(BlockQ8) == 36 && alignof(BlockQ8) == alignof(float));

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };

[[nodiscard]] bool backend_available(Backend backend) noexcept;
// An unavailable request falls back to the fastest available lower ISA.
[[nodiscard]] Backend resolve_backend(Backend request = Backend::Auto) noexcept;

struct MatrixView {
    std::span<const BlockIQ2XXS> weights;
    std::size_t rows, cols, stride_blocks;

    [[nodiscard]] bool valid() const noexcept;
};

struct ExpertView {
    MatrixView gate, up, down;

    [[nodiscard]] bool valid() const noexcept;
    // Includes alignment slack. Returns zero for invalid views, batches or overflow.
    [[nodiscard]] std::size_t scratch_bytes(std::size_t m = 1) const noexcept;
};

// Offline encoder for finite weights. Returns false on non-finite or unrepresentable scale.
[[nodiscard]] bool quantize_block(std::span<const float, QK> x, BlockIQ2XXS& out) noexcept;
void dequantize(const BlockIQ2XXS& block, std::span<float, QK> out) noexcept;

// Buffers are non-overlapping. Use finite FP32 inputs and contiguous token-major
// vectors. Output spans may have spare capacity. False indicates invalid dimensions.
[[nodiscard]] bool quantize_q8(std::span<const float> x, std::span<BlockQ8> out,
                               Backend backend = Backend::Auto) noexcept;

// Requires exactly eight Q8 groups per weight block. Invalid sizes return NaN.
[[nodiscard]] float dot_iq2xxs_q8(std::span<const BlockIQ2XXS> weights,
                                  std::span<const BlockQ8> x,
                                  Backend backend = Backend::Auto) noexcept;

// For each token, compute y[rows] = weights[rows,cols] * x[cols].
[[nodiscard]] bool gemv_iq2xxs(MatrixView weights, std::span<const BlockQ8> x,
                               std::span<float> y, std::size_t m = 1,
                               Backend backend = Backend::Auto) noexcept;

// Independent FP32 reference. Decodes each weight before multiplying.
[[nodiscard]] bool gemv_fp32(MatrixView weights, std::span<const float> x,
                             std::span<float> y, std::size_t m = 1) noexcept;

[[nodiscard]] bool forward(ExpertView expert, std::span<const float> x, std::span<float> y,
                           std::span<std::byte> scratch, std::size_t m = 1,
                           Backend backend = Backend::Auto) noexcept;

} // namespace iq2xxs
