// SPDX-License-Identifier: MIT
#pragma once

#include "grid.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace iq3s {
inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_tokens = 8;

struct BlockIQ3S {
    std::uint16_t d;
    std::uint8_t qs[64];
    std::uint8_t qh[8];
    std::uint8_t signs[32];
    std::uint8_t scales[4];
};
static_assert(std::is_trivially_copyable_v<BlockIQ3S> && sizeof(BlockIQ3S) == 110);
static_assert(offsetof(BlockIQ3S, qs) == 2 && offsetof(BlockIQ3S, qh) == 66 &&
              offsetof(BlockIQ3S, signs) == 74 && offsetof(BlockIQ3S, scales) == 106);

struct BlockQ8K {
    float d;
    std::int8_t qs[256];
    std::int16_t bsums[16]; // Sum of each consecutive 16 activations
};
static_assert(sizeof(BlockQ8K) == 292);

enum class Status { Ok, InvalidArgument, InsufficientScratch, UnsupportedBackend, OutOfRange };
enum class Backend { Auto, Scalar, AVX2, AVXVNNI };
[[nodiscard]] bool available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] const char* backend_name(Backend backend) noexcept;

constexpr float fp16_to_fp32(std::uint16_t bits) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const unsigned exponent = (bits >> 10) & 31u;
    const unsigned fraction = bits & 1023u;
    if (exponent == 0) {
        const float value = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -value : value;
    }
    const unsigned e = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(sign | (e << 23) | (fraction << 13));
}

std::uint16_t fp32_to_fp16(float value) noexcept;

// Four consecutive weights share a grid index. A set sign bit means negative.
struct Codes {
    std::uint16_t indices[64];
    std::uint8_t signs[32];
    std::uint8_t scales[8];
};
[[nodiscard]] Status pack_block(std::uint16_t d, const Codes& codes, BlockIQ3S& out) noexcept;
[[nodiscard]] Status quantize_iq3s(std::span<const float> src, std::span<BlockIQ3S> dst) noexcept;
[[nodiscard]] Status quantize_q8k(std::span<const float> src, std::span<BlockQ8K> dst) noexcept;
void dequantize(const BlockIQ3S& block, std::span<float, QK_K> dst) noexcept;

// Strides are in bytes. Padding after the last row is optional.
// The storage can start at any byte address and must outlive all uses.
struct MatrixView {
    std::span<const std::byte> bytes;
    std::size_t rows{}, cols{}, stride_bytes{};
    [[nodiscard]] bool valid() const noexcept;
};

struct ExpertView {
    MatrixView gate, up, down; // [I,H], [I,H], [H,I]
    [[nodiscard]] bool valid() const noexcept;
};

[[nodiscard]] Status gemv_reference(MatrixView w, std::span<const float> x,
                                    std::span<float> y) noexcept;

// Tokens occupy consecutive rows. Supply valid Q8_K sums, including for external data.
[[nodiscard]] Status gemm(MatrixView w, std::span<const BlockQ8K> x, std::size_t m,
                          std::span<float> y, Backend backend = Backend::Auto) noexcept;

// Returns zero for invalid shapes. Scratch must be disjoint from all other storage.
[[nodiscard]] std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept;
// Input and output each contain M*H floats. In-place execution is supported.
[[nodiscard]] Status forward(const ExpertView& expert, std::span<const float> x, std::size_t m,
                             std::span<float> y, std::span<std::byte> scratch,
                             Backend backend = Backend::Auto) noexcept;
} // namespace iq3s
