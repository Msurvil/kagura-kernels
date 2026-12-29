#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace prefill {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct BFloat16 {
    std::uint16_t bits{};

    constexpr BFloat16() noexcept = default;

    // Round to nearest, ties to even. Keep NaNs quiet even if their payload
    // is confined to the discarded bits.
    constexpr explicit BFloat16(float value) noexcept {
        const auto word = std::bit_cast<std::uint32_t>(value);
        if ((word & 0x7fffffffu) > 0x7f800000u) {
            bits = static_cast<std::uint16_t>((word >> 16) | 0x40u);
        } else {
            bits = static_cast<std::uint16_t>((word + 0x7fffu + ((word >> 16) & 1u)) >> 16);
        }
    }

    constexpr explicit operator float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
};

static_assert(sizeof(BFloat16) == 2);

} // namespace prefill
