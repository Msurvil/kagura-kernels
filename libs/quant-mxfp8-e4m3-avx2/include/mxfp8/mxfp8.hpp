#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace mxfp8 {

inline constexpr std::size_t block_size = 32;
inline constexpr std::uint8_t unit_scale = 127;
inline constexpr std::uint8_t nan_scale = 255;

struct Block {
    std::array<std::uint8_t, block_size> codes{};
    std::uint8_t scale = unit_scale;

    bool operator==(const Block&) const = default;
};

static_assert(sizeof(Block) == 33 && offsetof(Block, scale) == 32);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

using InputBlock = std::span<const float, block_size>;
using OutputBlock = std::span<float, block_size>;

// Use disjoint input and output storage. Bulk operations check lengths before
// writing. A failed length check returns false or an empty optional.
namespace scalar {
std::uint8_t encode_value(float value, std::uint8_t scale = unit_scale) noexcept;
float decode_value(std::uint8_t code, std::uint8_t scale = unit_scale) noexcept;
double decode_value_f64(std::uint8_t code, std::uint8_t scale = unit_scale) noexcept;

Block encode_block(InputBlock input) noexcept;
Block encode_block(InputBlock input, std::uint8_t scale) noexcept;
void decode_block(const Block& input, OutputBlock output) noexcept;

[[nodiscard]] bool encode(std::span<const float> input, std::span<Block> output) noexcept;
[[nodiscard]] bool decode(std::span<const Block> input, std::span<float> output) noexcept;

// Accumulate products of the decoded FP32 values in FP64.
[[nodiscard]] std::optional<double> dot(std::span<const Block> lhs,
                                       std::span<const float> rhs) noexcept;
[[nodiscard]] std::optional<double> dot(std::span<const Block> lhs,
                                       std::span<const Block> rhs) noexcept;
} // namespace scalar

// Requires AVX2 and FMA. Rounding of the codec is independent of MXCSR.
// Dot products use FP32 FMA and a vector reduction, so their order differs
// from the scalar reference.
namespace avx2 {
Block encode_block(InputBlock input) noexcept;
Block encode_block(InputBlock input, std::uint8_t scale) noexcept;
void decode_block(const Block& input, OutputBlock output) noexcept;

[[nodiscard]] bool encode(std::span<const float> input, std::span<Block> output) noexcept;
[[nodiscard]] bool decode(std::span<const Block> input, std::span<float> output) noexcept;
[[nodiscard]] std::optional<float> dot(std::span<const Block> lhs,
                                      std::span<const float> rhs) noexcept;
[[nodiscard]] std::optional<float> dot(std::span<const Block> lhs,
                                      std::span<const Block> rhs) noexcept;
} // namespace avx2
} // namespace mxfp8
