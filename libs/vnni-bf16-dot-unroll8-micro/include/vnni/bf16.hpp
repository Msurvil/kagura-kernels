#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace vnni {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct bf16 {
    std::uint16_t bits;

    // Round to nearest, breaking ties towards the even significand. A NaN
    // with its only payload bits in the low half must remain a NaN.
    [[nodiscard]] static constexpr bf16 from_float(float value) noexcept {
        const auto word = std::bit_cast<std::uint32_t>(value);
        if ((word & 0x7fff'ffffu) > 0x7f80'0000u) {
            return {static_cast<std::uint16_t>((word >> 16) | 0x0040u)};
        }
        const auto rounded = word + 0x7fffu + ((word >> 16) & 1u);
        return {static_cast<std::uint16_t>(rounded >> 16)};
    }

    [[nodiscard]] constexpr float to_float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
};

static_assert(sizeof(bf16) == 2);

} // namespace vnni
