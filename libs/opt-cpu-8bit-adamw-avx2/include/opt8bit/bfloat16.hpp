#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace opt8bit {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct BFloat16 {
    std::uint16_t bits{};

    constexpr BFloat16() noexcept = default;
    constexpr explicit BFloat16(float value) noexcept {
        const auto raw = std::bit_cast<std::uint32_t>(value);
        bits = narrow(raw, 0x7fffu + ((raw >> 16) & 1u));
    }

    // A uniform 16-bit addend rounds up in proportion to the discarded fraction.
    static constexpr BFloat16 stochastic(float value, std::uint16_t noise) noexcept {
        BFloat16 result;
        result.bits = narrow(std::bit_cast<std::uint32_t>(value), noise);
        return result;
    }

    constexpr explicit operator float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }

    constexpr bool operator==(const BFloat16&) const noexcept = default;

private:
    static constexpr std::uint16_t narrow(std::uint32_t raw, std::uint32_t addend) noexcept {
        if ((raw & 0x7fffffffu) > 0x7f800000u) {
            return static_cast<std::uint16_t>((raw >> 16) | 0x40u);
        }
        return static_cast<std::uint16_t>((raw + addend) >> 16);
    }
};

static_assert(sizeof(BFloat16) == 2);

} // namespace opt8bit
