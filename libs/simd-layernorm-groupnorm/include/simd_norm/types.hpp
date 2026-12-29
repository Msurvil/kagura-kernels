// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace simd_norm {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

namespace detail {
// Round an unsigned significand to nearest, resolving exact ties to even.
constexpr std::uint32_t round_shift(std::uint32_t value, unsigned shift) noexcept {
    const auto half = 1u << (shift - 1);
    return (value + (half - 1u) + ((value >> shift) & 1u)) >> shift;
}

constexpr std::uint16_t encode_half(float value) noexcept {
    const auto raw = std::bit_cast<std::uint32_t>(value);
    const auto sign = (raw >> 16) & 0x8000u;
    const auto mag = raw & 0x7fffffffu;
    std::uint32_t result;
    if (mag > 0x7f800000u) {
        result = 0x7e00u | ((mag >> 13) & 0x03ffu); // Quiet NaN with payload.
    } else if (mag >= 0x47800000u) {
        result = 0x7c00u;
    } else if (mag >= 0x38800000u) {
        result = round_shift(mag - 0x38000000u, 13);
    } else if (mag > 0x33000000u) {
        // Subnormal: shift the implicit leading bit into the stored fraction.
        result = round_shift(0x800000u | (mag & 0x7fffffu), 126u - (mag >> 23));
    } else {
        result = 0;
    }
    return static_cast<std::uint16_t>(sign | result);
}
} // namespace detail

struct fp16 {
    std::uint16_t bits{};
    constexpr fp16() noexcept = default;
    constexpr explicit fp16(float value) noexcept : bits(detail::encode_half(value)) {}

    constexpr explicit operator float() const noexcept {
        const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
        const auto mag = static_cast<std::uint32_t>(bits & 0x7fffu);
        if (mag < 0x0400u) {
            const float value = static_cast<float>(mag) * 0x1p-24f;
            return sign ? -value : value;
        }
        const auto offset = mag >= 0x7c00u ? 0x70000000u : 0x38000000u;
        return std::bit_cast<float>(sign | ((mag << 13) + offset));
    }
};

struct bf16 {
    std::uint16_t bits{};
    constexpr bf16() noexcept = default;
    constexpr explicit bf16(float value) noexcept {
        const auto raw = std::bit_cast<std::uint32_t>(value);
        const bool nan = (raw & 0x7fffffffu) > 0x7f800000u;
        bits = static_cast<std::uint16_t>(nan ? ((raw >> 16) | 0x40u)
                                              : detail::round_shift(raw, 16));
    }
    constexpr explicit operator float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }
};

static_assert(sizeof(fp16) == 2 && sizeof(bf16) == 2);

} // namespace simd_norm
