#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace swiglu_q8 {

inline constexpr std::size_t block_size = 32;
inline constexpr std::size_t max_rows = 8;

enum class Precision { fp32, bf16 };

struct Batch {
    std::size_t rows;
    std::size_t width;
    std::span<const float> gate;
    std::span<const float> up;
};

struct Block {
    float d;
    std::int8_t qs[block_size];
    std::uint8_t uq[block_size];
    std::int16_t bsums[2];
};
static_assert(sizeof(Block) == 72);

// Each row occupies width contiguous floats and produces width / 32 blocks.
// Invalid shapes, short buffers and overlapping writes return false before
// touching the output. The two read-only inputs may alias one another.
[[nodiscard]] bool fused(Batch batch, std::span<Block> output,
                         Precision precision = Precision::fp32) noexcept;

// Materializes rows * width FP32 activations, including any BF16 rounding.
[[nodiscard]] bool unfused(Batch batch, std::span<Block> output,
                           std::span<float> scratch,
                           Precision precision = Precision::fp32) noexcept;

// Independent scalar path using double-precision std::exp and FP32 quantization.
[[nodiscard]] bool reference(Batch batch, std::span<Block> output,
                             Precision precision = Precision::fp32) noexcept;

} // namespace swiglu_q8
