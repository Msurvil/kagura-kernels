#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace draft_mla {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

// Both storage types are aggregates, so a cache can also be populated from raw bits.
struct BFloat16 {
    std::uint16_t bits;

    static constexpr BFloat16 from_float(float value) noexcept {
        const auto word = std::bit_cast<std::uint32_t>(value);
        if ((word & 0x7fffffffU) > 0x7f800000U) {
            return {static_cast<std::uint16_t>((word >> 16) | 0x0040U)};
        }
        const auto rounded = word + 0x7fffU + ((word >> 16) & 1U);
        return {static_cast<std::uint16_t>(rounded >> 16)};
    }

    constexpr explicit operator float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
};

struct Float16 {
    std::uint16_t bits;

    static constexpr Float16 from_float(float value) noexcept {
        const auto word = std::bit_cast<std::uint32_t>(value);
        const auto sign = (word >> 16) & 0x8000U;
        const auto fraction = word & 0x007fffffU;
        const int exponent = static_cast<int>((word >> 23) & 255U) - 127;
        if (exponent > 15) {
            const auto payload = (exponent == 128 && fraction != 0)
                                     ? (0x0200U | (fraction >> 13)) : 0U;
            return {static_cast<std::uint16_t>(sign | 0x7c00U | payload)};
        }
        if (exponent < -25) {
            return {static_cast<std::uint16_t>(sign)};
        }

        // Subnormals shift the implicit leading one into the stored fraction.
        const bool normal = exponent >= -14;
        const auto base = normal ? static_cast<std::uint32_t>(exponent + 15) << 10 : 0U;
        const auto significand = normal ? fraction : (fraction | 0x00800000U);
        const int shift = normal ? 13 : -exponent - 1;
        const auto half = 1U << (shift - 1);
        const auto even = (significand >> shift) & 1U;
        const auto rounded = (significand + half - 1 + even) >> shift;
        return {static_cast<std::uint16_t>(sign | (base + rounded))};
    }

    constexpr explicit operator float() const noexcept {
        const auto sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16;
        const auto exponent = (bits >> 10) & 31U;
        const auto fraction = bits & 1023U;
        if (exponent == 0) {
            const float magnitude = static_cast<float>(fraction) * 0x1p-24f;
            return sign ? -magnitude : magnitude;
        }
        const auto biased = exponent == 31 ? 255U : exponent + 112U;
        return std::bit_cast<float>(sign | (biased << 23) | (fraction << 13));
    }
};

static_assert(sizeof(BFloat16) == 2 && sizeof(Float16) == 2);

} // namespace draft_mla
