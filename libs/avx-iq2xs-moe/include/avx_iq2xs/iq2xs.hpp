#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "tables.hpp"

namespace avx_iq2xs {

inline constexpr std::size_t QK_K = 256;
inline constexpr std::size_t max_batch = 8;

struct BlockIQ2XS {
    std::uint16_t d;
    std::uint16_t qs[32];
    std::uint8_t scales[8];
};
static_assert(sizeof(BlockIQ2XS) == 74 && offsetof(BlockIQ2XS, qs) == 2 &&
              offsetof(BlockIQ2XS, scales) == 66);
static_assert(std::is_trivially_copyable_v<BlockIQ2XS>);

struct BlockQ8K {
    float d;
    std::int8_t qs[QK_K];
    std::int16_t bsums[16]; // Sum of each consecutive group of 16 codes.
};
static_assert(sizeof(BlockQ8K) == 292);

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };
enum class Status { Ok, InvalidShape, InsufficientBuffer, UnsupportedBackend };

bool available(Backend backend) noexcept;
Backend best_backend() noexcept;

float fp16_to_fp32(std::uint16_t bits) noexcept;
std::uint16_t fp32_to_fp16(float value) noexcept;
constexpr std::uint16_t pack_entry(unsigned grid_index, unsigned sign_index) noexcept {
    return static_cast<std::uint16_t>((grid_index & 511u) | ((sign_index & 127u) << 9));
}

// Offline encoder and independent FP32 decoder for a single super-block.
BlockIQ2XS quantize_iq2xs(std::span<const float, QK_K> weights) noexcept;
void dequantize(const BlockIQ2XS& block, std::span<float, QK_K> weights) noexcept;
Status quantize_q8_k(std::span<const float> input, std::span<BlockQ8K> output) noexcept;

// Row-major little-endian IQ2_XS bytes. No base or row alignment is required.
struct MatrixView {
    std::span<const std::byte> data;
    std::size_t rows;
    std::size_t cols;
    std::size_t stride_bytes;

    bool valid() const noexcept;
};

struct ExpertView {
    MatrixView gate; // I x H
    MatrixView up;   // I x H
    MatrixView down; // H x I

    bool valid() const noexcept;
};

// Inputs and outputs are contiguous, token-major. Quantized inputs include bsums.
Status gemv_reference(const MatrixView& weights, std::span<const float> input,
                      std::span<float> output, std::size_t m) noexcept;
Status gemv(const MatrixView& weights, std::span<const BlockQ8K> input,
            std::span<float> output, std::size_t m, Backend backend = Backend::Auto) noexcept;

// Returns zero on invalid dimensions or overflow. Scratch can start at any byte.
std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept;
Status forward(const ExpertView& expert, std::span<const float> input,
               std::span<float> output, std::size_t m, std::span<std::byte> scratch,
               Backend backend = Backend::Auto) noexcept;

} // namespace avx_iq2xs
