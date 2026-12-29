#pragma once

#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace fp_cvt {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<float>::digits == 24);

enum class format : std::uint8_t { fp32, fp16, bf16, e4m3, e5m2 };

template<format F>
using storage_t = std::conditional_t<F == format::fp32, float,
                  std::conditional_t<F == format::fp16 || F == format::bf16,
                                     std::uint16_t, std::uint8_t>>;

namespace detail {

constexpr std::uint32_t infinity = 0x7f800000u;
constexpr std::uint32_t quiet_bit = 0x00400000u;

// Parameters for the formats with a narrower exponent than binary32.
template<format F>
struct layout {
    static_assert(F == format::fp16 || F == format::e4m3 || F == format::e5m2);
    static constexpr unsigned fraction = F == format::fp16 ? 10 : F == format::e4m3 ? 3 : 2;
    static constexpr unsigned shift = 23 - fraction;
    static constexpr unsigned bias = F == format::e4m3 ? 7 : 15;
    static constexpr unsigned delta = 127 - bias;
    static constexpr unsigned sign = F == format::fp16 ? 0x8000 : 0x80;
    static constexpr unsigned unit = 1u << fraction;
    static constexpr unsigned limit = F == format::e4m3 ? 0x7e : 31 * unit;
};

// Every finite input is representable exactly in binary32. Keep the original
// NaN fraction aligned at the high end until the destination is known.
template<format From>
constexpr std::uint32_t widen(storage_t<From> x) noexcept {
    if constexpr (From == format::fp32) {
        return std::bit_cast<std::uint32_t>(x);
    } else if constexpr (From == format::bf16) {
        return std::uint32_t{x} << 16;
    } else {
        using L = layout<From>;
        const auto sign = (x & L::sign) ? 0x80000000u : 0u;
        const auto mag = x & (L::sign - 1);
        const auto frac = mag & (L::unit - 1);
        if (mag == 0) return sign;
        if (mag < L::unit) {
            const auto distance = L::fraction + 1 - std::bit_width(frac);
            const auto exponent = L::delta + 1 - distance;
            return sign | (exponent << 23) | ((frac << (L::shift + distance)) & 0x7fffffu);
        }
        if (mag > L::limit || (From != format::e4m3 && mag == L::limit)) {
            return sign | infinity | (frac << L::shift);
        }
        return sign | ((mag << L::shift) + (L::delta << 23));
    }
}

// The bias rounds exact ties up only when the retained bit is odd.
// Callers use distances from 13 through 24.
constexpr std::uint32_t round_shift(std::uint32_t value, unsigned distance) noexcept {
    const auto bias = (1u << (distance - 1)) - 1;
    return (value + bias + ((value >> distance) & 1u)) >> distance;
}

template<format To>
constexpr storage_t<To> narrow(std::uint32_t bits) noexcept {
    const auto mag = bits & 0x7fffffffu;
    if constexpr (To == format::fp32) {
        return std::bit_cast<float>(mag > infinity ? bits | quiet_bit : bits);
    } else if constexpr (To == format::bf16) {
        const auto result = mag > infinity ? (bits | quiet_bit) >> 16 : round_shift(bits, 16);
        return static_cast<std::uint16_t>(result);
    } else {
        using L = layout<To>;
        const auto sign = (bits >> 31) * L::sign;
        std::uint32_t result;
        if (mag > infinity) {
            if constexpr (To == format::e4m3) {
                result = 0x7f;
            } else {
                result = L::limit | (L::unit >> 1) | ((mag >> L::shift) & (L::unit - 1));
            }
        } else if (mag < ((L::delta + 1) << 23)) {
            // Shift the hidden bit with the fraction. Rounding can promote
            // the largest subnormal to the first normal.
            const auto distance = L::shift + L::delta + 1 - (mag >> 23);
            result = distance > 24 ? 0u : round_shift((mag & 0x7fffffu) | 0x800000u, distance);
        } else {
            const auto rounded = round_shift(mag - (L::delta << 23), L::shift);
            result = rounded > L::limit ? L::limit : rounded;
        }
        return static_cast<storage_t<To>>(sign | result);
    }
}

} // namespace detail

// Same-format copies preserve every bit, including the signaling bit.
template<format To, format From>
constexpr storage_t<To> convert_one(storage_t<From> x) noexcept {
    if constexpr (To == From) return x;
    else return detail::narrow<To>(detail::widen<From>(x));
}

} // namespace fp_cvt
