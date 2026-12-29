#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace qlora {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

struct BFloat16 {
    std::uint16_t bits{};

    constexpr BFloat16() = default;

    // Round to nearest, ties to even. Keep NaNs quiet and distinct from infinity.
    explicit constexpr BFloat16(float value) noexcept {
        auto u = std::bit_cast<std::uint32_t>(value);
        if ((u & 0x7fffffffU) > 0x7f800000U) {
            bits = static_cast<std::uint16_t>((u >> 16) | 0x40U);
        } else {
            u += 0x7fffU + ((u >> 16) & 1U);
            bits = static_cast<std::uint16_t>(u >> 16);
        }
    }

    explicit constexpr operator float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
};
static_assert(sizeof(BFloat16) == 2);

inline constexpr std::size_t block_size = 32;

struct Block {
    std::uint8_t scale{};
    std::array<std::uint8_t, 16> data{}; // Low nibble first in each byte.

    // Precondition: index < block_size.
    [[nodiscard]] constexpr std::uint8_t code(std::size_t index) const noexcept {
        return (data[index / 2] >> (4 * (index % 2))) & 15U;
    }
};
static_assert(sizeof(Block) == 17 && alignof(Block) == 1);

namespace detail {
inline constexpr std::array<float, 16> values{
    0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6
};
} // namespace detail

[[nodiscard]] constexpr float e2m1(std::uint8_t code) noexcept {
    return detail::values[code & 15U];
}

[[nodiscard]] constexpr float e8m0(std::uint8_t scale) noexcept {
    // 2^-127 is a representable binary32 subnormal.
    if (scale == 0) return 0x1p-127f;
    if (scale == 255) return std::numeric_limits<float>::quiet_NaN();
    return std::bit_cast<float>(static_cast<std::uint32_t>(scale) << 23);
}

template<std::floating_point Real>
constexpr void decode_block(const Block& block, std::span<Real, block_size> out) noexcept {
    const Real scale = e8m0(block.scale);
    for (std::size_t i = 0; i < block_size; ++i)
        out[i] = scale * static_cast<Real>(e2m1(block.code(i)));
}

} // namespace qlora
