#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace mxfp4 {

inline constexpr std::size_t block_size = 32;
inline constexpr std::uint8_t nan_scale = 255;
inline constexpr std::array<float, 8> magnitudes{0, 0.5f, 1, 1.5f, 2, 3, 4, 6};

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);

[[nodiscard]] constexpr double scale_value(std::uint8_t scale) noexcept {
    if (scale == nan_scale) return std::numeric_limits<double>::quiet_NaN();
    const std::uint64_t biased = 1023 - 127 + scale;
    return std::bit_cast<double>(biased << 52);
}

struct Block {
    std::uint8_t scale = 127;
    std::array<std::uint8_t, block_size / 2> data{};

    // The earlier element in each pair occupies the low nibble.
    [[nodiscard]] constexpr std::uint8_t code(std::size_t i) const noexcept {
        return (data[i / 2] >> (4 * (i % 2))) & 15;
    }
    bool operator==(const Block&) const = default;
};
static_assert(sizeof(Block) == 17 && alignof(Block) == 1);
static_assert(std::is_trivially_copyable_v<Block>);

enum class Mode { AbsMax, MseOptimal, ImportanceWeighted, StochasticRounding };
enum class Backend { Auto, Scalar, Avx2 };

struct Options {
    Mode mode = Mode::AbsMax;
    Backend backend = Backend::Auto;
    std::uint64_t seed = 0;
    std::uint64_t first_block = 0;
};

[[nodiscard]] bool avx2_available() noexcept;

// Spans must be disjoint and contain exactly 32 values per block. Supply one
// finite, nonnegative importance per value only in ImportanceWeighted mode.
// An invalid request returns false without modifying the destination.
[[nodiscard]] bool encode(std::span<const float> values, std::span<Block> blocks,
                          Options options = {}, std::span<const float> weights = {}) noexcept;
[[nodiscard]] bool encode(std::span<const double> values, std::span<Block> blocks,
                          Options options = {}, std::span<const double> weights = {}) noexcept;
[[nodiscard]] bool decode(std::span<const Block> blocks, std::span<float> values,
                          Backend backend = Backend::Auto) noexcept;
[[nodiscard]] bool decode(std::span<const Block> blocks, std::span<double> values,
                          Backend backend = Backend::Auto) noexcept;

} // namespace mxfp4
