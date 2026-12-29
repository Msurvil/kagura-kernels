// SPDX-License-Identifier: MIT
#pragma once

#include "grid.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace iq2s {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_tokens = 8;

struct BlockIQ2S {
    std::uint16_t d;
    std::uint8_t qs[64];
    std::uint8_t qh[8];
    std::uint8_t scales[8];
};
static_assert(std::endian::native == std::endian::little);
static_assert(std::is_trivially_copyable_v<BlockIQ2S> && sizeof(BlockIQ2S) == 82);
static_assert(offsetof(BlockIQ2S, qs) == 2 && offsetof(BlockIQ2S, qh) == 66 &&
              offsetof(BlockIQ2S, scales) == 74);

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[16]; // signed sums of consecutive groups of 16
};
static_assert(sizeof(BlockQ8K) == 292);

struct IQ2SCodes {
    std::uint16_t d;
    std::array<std::uint16_t, 32> indices;
    std::array<std::uint8_t, 32> signs;  // bit j set means weight j is negative
    std::array<std::uint8_t, 16> scales;
};

inline float fp16_to_fp32(std::uint16_t bits) noexcept {
    const unsigned exp = (bits >> 10) & 31;
    const unsigned frac = bits & 1023;
    const std::uint32_t sign = (bits & 0x8000U) << 16;
    if (!exp) {
        const float value = static_cast<float>(frac) * 0x1p-24f;
        return sign ? -value : value;
    }
    const unsigned biased = exp == 31 ? 255 : exp + 112;
    return std::bit_cast<float>(sign | (biased << 23) | (frac << 13));
}

std::uint16_t fp32_to_fp16(float value) noexcept;
[[nodiscard]] bool pack(const IQ2SCodes& codes, BlockIQ2S& dst) noexcept;
[[nodiscard]] bool quantize_iq2s(std::span<const float, QK_K> src, BlockIQ2S& dst) noexcept;
void dequantize(const BlockIQ2S& src, std::span<float, QK_K> dst) noexcept;

// Quantize whole blocks into caller storage. No padding or temporary allocation.
[[nodiscard]] bool quantize_q8_k(std::span<const float> src,
                                std::span<BlockQ8K> dst) noexcept;

// Rows contain contiguous 82-byte blocks. Padding between rows is optional.
// Storage need not be aligned. The caller owns it for the duration of each call.
struct MatrixView {
    std::span<const std::byte> bytes;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::size_t row_stride_bytes = 0;

    [[nodiscard]] std::size_t stride() const noexcept {
        return row_stride_bytes ? row_stride_bytes : cols / QK_K * sizeof(BlockIQ2S);
    }
    [[nodiscard]] bool valid() const noexcept;
};

struct ExpertView {
    MatrixView gate; // [I, H]
    MatrixView up;   // [I, H]
    MatrixView down; // [H, I]

    [[nodiscard]] bool valid() const noexcept;
};

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };
[[nodiscard]] bool available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;

// Token-major x[M,cols], y[M,rows]. gemv takes cols/256 Q8_K blocks per token.
// Explicitly requesting an unavailable backend returns false.
[[nodiscard]] bool gemv_f32(const MatrixView& w, std::size_t tokens,
                            std::span<const float> x, std::span<float> y) noexcept;
[[nodiscard]] bool gemv(const MatrixView& w, std::size_t tokens,
                        std::span<const BlockQ8K> x, std::span<float> y,
                        Backend backend = Backend::Auto) noexcept;

// Zero means invalid shape/batch. Scratch may start at any byte alignment.
[[nodiscard]] std::size_t scratch_bytes(const ExpertView& expert, std::size_t tokens) noexcept;
// Dense x and y are [M,H]. y may alias x. Scratch must be exclusive to this call.
[[nodiscard]] bool forward(const ExpertView& expert, std::size_t tokens,
                           std::span<const float> x, std::span<float> y,
                           std::span<std::byte> scratch,
                           Backend backend = Backend::Auto) noexcept;

} // namespace iq2s
