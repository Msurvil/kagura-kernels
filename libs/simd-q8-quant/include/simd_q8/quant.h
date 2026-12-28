// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace simd_q8 {

inline constexpr std::size_t block_size = 32;

struct BlockQ8_1 {
    std::uint16_t d, s;  // IEEE binary16 bits
    std::int8_t qs[block_size];
};

struct BlockQ8_1F32 {
    float d, s;
    std::int8_t qs[block_size];
};

static_assert(std::is_standard_layout_v<BlockQ8_1> && sizeof(BlockQ8_1) == 36);
static_assert(offsetof(BlockQ8_1, d) == 0 && offsetof(BlockQ8_1, s) == 2 &&
              offsetof(BlockQ8_1, qs) == 4);
static_assert(std::is_standard_layout_v<BlockQ8_1F32> && sizeof(BlockQ8_1F32) == 40);
static_assert(offsetof(BlockQ8_1F32, d) == 0 && offsetof(BlockQ8_1F32, s) == 4 &&
              offsetof(BlockQ8_1F32, qs) == 8);

[[nodiscard]] constexpr std::size_t block_count(std::size_t n) noexcept {
    return n / block_size + (n % block_size != 0);
}

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };

// Returns the fastest supported backend up to the requested level.
// Passing a backend to a kernel affects only that call.
[[nodiscard]] Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

// n counts elements. Output must not overlap input. Quantizers write
// block_count(n) blocks, padding unused lanes with zeros. BF16 is raw bits.
// Dequantization and swiglu_fp32 write exactly n floats. n == 0 is a no-op.
void quantize_fp32_to_q8_1(const float* src, BlockQ8_1* dst, std::size_t n,
                          Backend backend = Backend::Auto) noexcept;
void quantize_bf16_to_q8_1(const std::uint16_t* src, BlockQ8_1* dst, std::size_t n,
                          Backend backend = Backend::Auto) noexcept;
void fused_swiglu_fp32_to_q8_1(const float* gate, const float* up, BlockQ8_1* dst,
                              std::size_t n, Backend backend = Backend::Auto) noexcept;
void dequantize_q8_1_to_fp32(const BlockQ8_1* src, float* dst, std::size_t n,
                            Backend backend = Backend::Auto) noexcept;

void quantize_fp32_to_q8_1(const float* src, BlockQ8_1F32* dst, std::size_t n,
                          Backend backend = Backend::Auto) noexcept;
void quantize_bf16_to_q8_1(const std::uint16_t* src, BlockQ8_1F32* dst, std::size_t n,
                          Backend backend = Backend::Auto) noexcept;
void fused_swiglu_fp32_to_q8_1(const float* gate, const float* up, BlockQ8_1F32* dst,
                              std::size_t n, Backend backend = Backend::Auto) noexcept;
void dequantize_q8_1_to_fp32(const BlockQ8_1F32* src, float* dst, std::size_t n,
                            Backend backend = Backend::Auto) noexcept;

// The same activation as the fused kernel, useful for FP32 consumers and baselines.
void swiglu_fp32(const float* gate, const float* up, float* dst, std::size_t n,
                 Backend backend = Backend::Auto) noexcept;

}  // namespace simd_q8
