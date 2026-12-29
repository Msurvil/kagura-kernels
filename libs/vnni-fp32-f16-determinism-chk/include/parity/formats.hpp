#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace parity {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

struct Fp16 {
    std::uint16_t bits{};

    static constexpr Fp16 from_float(float value) noexcept {
        const auto raw = std::bit_cast<std::uint32_t>(value);
        const unsigned sign = (raw >> 16) & 0x8000;
        const unsigned exp = (raw >> 23) & 255;
        const unsigned frac = raw & 0x7fffff;
        unsigned magnitude = 0;
        if (exp >= 143) {
            magnitude = 0x7c00;
            if (exp == 255 && frac != 0) magnitude |= 0x200 | (frac >> 13);
        } else if (exp >= 102) {
            // Align the leading bit with the subnormal grid below 2^-14.
            const unsigned shift = exp < 113 ? 126 - exp : 13;
            const unsigned sig = frac | 0x800000;
            const unsigned halfway = 1u << (shift - 1);
            const unsigned base = exp < 113 ? 0 : (exp - 113) << 10;
            magnitude = base + ((sig + halfway - 1 + ((sig >> shift) & 1)) >> shift);
        }
        return {static_cast<std::uint16_t>(sign | magnitude)};
    }

    constexpr float to_float() const noexcept {
        const std::uint32_t sign = (bits & 0x8000u) << 16;
        unsigned exp = (bits >> 10) & 31;
        unsigned frac = bits & 1023;
        if (exp == 0) {
            if (!frac) return std::bit_cast<float>(sign);
            exp = 113;
            while (frac < 1024) {
                frac <<= 1;
                --exp;
            }
            frac -= 1024;
        } else if (exp == 31) {
            exp = 255;
            if (frac) frac |= 0x200;
        } else {
            exp += 112;
        }
        return std::bit_cast<float>(sign | (exp << 23) | (frac << 13));
    }
};

struct Bf16 {
    std::uint16_t bits{};

    static constexpr Bf16 from_float(float value) noexcept {
        const auto raw = std::bit_cast<std::uint32_t>(value);
        if ((raw & 0x7fffffff) > 0x7f800000)
            return {static_cast<std::uint16_t>((raw >> 16) | 0x40)};
        return {static_cast<std::uint16_t>((raw + 0x7fff + ((raw >> 16) & 1)) >> 16)};
    }

    constexpr float to_float() const noexcept {
        return std::bit_cast<float>(std::uint32_t{bits} << 16);
    }
};

static_assert(sizeof(Fp16) == 2 && sizeof(Bf16) == 2);
} // namespace parity
