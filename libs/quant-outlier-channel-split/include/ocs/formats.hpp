#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace ocs {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

namespace detail {
// Round an unsigned significand to nearest, with halfway cases going to even.
constexpr std::uint32_t round_shift(std::uint32_t bits, unsigned shift) noexcept {
    const auto high = bits >> shift;
    const auto half = 1u << (shift - 1);
    const auto low = bits & ((1u << shift) - 1u);
    return high + (low > half || (low == half && (high & 1u)));
}
} // namespace detail

constexpr std::uint16_t to_fp16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto mag = bits & 0x7fffffffu;
    const int exponent = static_cast<int>(mag >> 23) - 127;
    std::uint32_t result = 0;
    if (mag > 0x7f800000u) {
        result = 0x7e00u;
    } else if (exponent > 15) {
        result = 0x7c00u;
    } else if (exponent >= -14) {
        result = detail::round_shift(mag, 13) - (112u << 10);
    } else if (exponent >= -25) {
        result = detail::round_shift((mag & 0x7fffffu) | 0x800000u,
                                     static_cast<unsigned>(-exponent - 1));
    }
    return static_cast<std::uint16_t>(sign | result);
}

constexpr float from_fp16(std::uint16_t value) noexcept {
    const auto sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
    auto exponent = (value >> 10) & 31u;
    auto fraction = value & 1023u;
    if (exponent == 0) {
        if (fraction == 0) return std::bit_cast<float>(sign);
        exponent = 113;
        while ((fraction & 1024u) == 0) {
            fraction <<= 1;
            --exponent;
        }
        fraction &= 1023u;
    } else {
        exponent = exponent == 31 ? 255 : exponent + 112;
    }
    return std::bit_cast<float>(sign | (exponent << 23) | (fraction << 13));
}

constexpr std::uint16_t to_bf16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
    return static_cast<std::uint16_t>(detail::round_shift(bits, 16));
}

constexpr float from_bf16(std::uint16_t value) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

} // namespace ocs
