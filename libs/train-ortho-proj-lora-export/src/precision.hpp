#pragma once

#include "detail.hpp"

#include <bit>

namespace ortho_lora::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

constexpr std::uint32_t round_shift(std::uint32_t value, unsigned shift) {
    const auto high = value >> shift;
    const auto low = value & ((1u << shift) - 1u);
    const auto half = 1u << (shift - 1u);
    return high + (low > half || (low == half && (high & 1u)));
}

// Inputs are finite. Carry into the all-ones exponent signals overflow.
constexpr std::uint16_t to_fp16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto exponent = (bits >> 23) & 0xffu;
    const auto mantissa = bits & 0x7fffffu;
    std::uint32_t magnitude = 0;
    if (exponent > 142) {
        magnitude = 0x7c00u;
    } else if (exponent >= 113) {
        magnitude = ((exponent - 112u) << 10) + round_shift(mantissa, 13);
    } else if (exponent >= 102) {
        magnitude = round_shift(0x800000u | mantissa, 126u - exponent);
    }
    return static_cast<std::uint16_t>(sign | magnitude);
}

constexpr float from_fp16(std::uint16_t value) {
    const auto sign = (static_cast<std::uint32_t>(value) & 0x8000u) << 16;
    std::uint32_t exponent = (value >> 10) & 31u;
    std::uint32_t fraction = value & 1023u;
    if (exponent == 0 && fraction != 0) {
        exponent = 113;
        while ((fraction & 1024u) == 0) {
            fraction <<= 1;
            --exponent;
        }
        fraction &= 1023u;
    } else if (exponent == 31) {
        exponent = 255;
    } else if (exponent != 0) {
        exponent += 112;
    }
    return std::bit_cast<float>(sign | (exponent << 23) | (fraction << 13));
}

constexpr std::uint16_t to_bf16(float value) {
    return static_cast<std::uint16_t>(round_shift(std::bit_cast<std::uint32_t>(value), 16));
}

constexpr float from_bf16(std::uint16_t value) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

} // namespace ortho_lora::detail
