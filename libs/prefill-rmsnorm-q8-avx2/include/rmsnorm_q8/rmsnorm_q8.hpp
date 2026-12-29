#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace rmsnorm_q8 {

inline constexpr std::size_t block_size = 32;
inline constexpr std::size_t max_rows = 512;

struct BFloat16 {
    std::uint16_t bits;

    // Round to nearest, ties to even. Keep finite inputs finite.
    static constexpr BFloat16 from_float(float value) noexcept {
        const auto word = std::bit_cast<std::uint32_t>(value);
        const auto magnitude = word & 0x7fffffffu;
        if (magnitude >= 0x7f800000u) {
            const auto quiet = magnitude > 0x7f800000u ? 0x40u : 0u;
            return {static_cast<std::uint16_t>((word >> 16) | quiet)};
        }
        if (magnitude >= 0x7f7f0000u) {
            return {static_cast<std::uint16_t>((word >> 16 & 0x8000u) | 0x7f7fu)};
        }
        return {static_cast<std::uint16_t>((word + 0x7fffu + ((word >> 16) & 1u)) >> 16)};
    }

    constexpr float to_float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
};

struct Block {
    std::int8_t q[block_size];
    float scale;
    std::int32_t sum;
};
static_assert(sizeof(Block) == 40 && offsetof(Block, scale) == 32 && offsetof(Block, sum) == 36);
static_assert(sizeof(BFloat16) == 2);

struct Shape {
    std::size_t rows;
    std::size_t width;
    float epsilon = 1e-5f;
};

enum class Status {
    ok,
    invalid_shape,
    invalid_epsilon,
    buffer_too_small,
    unsupported_cpu
};

[[nodiscard]] bool avx2_available() noexcept;

// Contiguous row-major input and output. Gamma has width entries and is
// shared by all rows. Writable spans must be disjoint from all other spans.
// Inputs and weights must be finite. Use round-to-nearest with gradual underflow.
[[nodiscard]] Status reference(Shape, std::span<const float> x, std::span<const float> gamma,
                               std::span<Block> output) noexcept;
[[nodiscard]] Status reference(Shape, std::span<const BFloat16> x, std::span<const float> gamma,
                               std::span<Block> output) noexcept;

[[nodiscard]] Status fused_avx2(Shape, std::span<const float> x, std::span<const float> gamma,
                                std::span<Block> output) noexcept;
[[nodiscard]] Status fused_avx2(Shape, std::span<const BFloat16> x, std::span<const float> gamma,
                                std::span<Block> output) noexcept;

// The baseline materializes all rows in workspace (rows * width floats).
[[nodiscard]] Status unfused_avx2(Shape, std::span<const float> x, std::span<const float> gamma,
                                  std::span<Block> output, std::span<float> workspace) noexcept;
[[nodiscard]] Status unfused_avx2(Shape, std::span<const BFloat16> x, std::span<const float> gamma,
                                  std::span<Block> output, std::span<float> workspace) noexcept;

} // namespace rmsnorm_q8
