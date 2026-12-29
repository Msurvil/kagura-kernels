// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace sm86 {
namespace detail {

// Plain arrays allow the same constant initializer to populate device storage.
template<class T, std::size_t N>
struct Table {
    T data[N]{};
    constexpr T operator[](std::size_t i) const noexcept { return data[i]; }
    static constexpr std::size_t size() noexcept { return N; }
};

// Spread eight pairs of bits to the low two bits of eight separate bytes.
constexpr std::uint64_t spread(std::uint64_t code) noexcept {
    code = (code | (code << 24)) & 0x000000ff000000ffULL;
    code = (code | (code << 12)) & 0x000f000f000f000fULL;
    return (code | (code << 6)) & 0x0303030303030303ULL;
}

template<bool Ternary, std::size_t N>
constexpr auto expand(const std::uint16_t (&codes)[N]) noexcept {
    Table<std::uint64_t, N> words{};
    constexpr std::uint64_t ones = 0x0101010101010101ULL;
    for (std::size_t i = 0; i < N; ++i) {
        const auto pairs = spread(codes[i]);
        const auto lo = pairs & ones;
        const auto hi = (pairs >> 1) & ones;
        // Only 00, 01 and 10 occur. No arithmetic carries between bytes.
        if constexpr (Ternary) words.data[i] = 255 * (ones - lo - hi) + hi;
        else words.data[i] = 8 * ones + 17 * lo + 35 * hi;
    }
    return words;
}

constexpr auto signs() noexcept {
    Table<std::uint8_t, 128> result{};
    for (unsigned i = 0; i < 128; ++i) {
        unsigned parity = i ^ (i >> 4);
        parity ^= parity >> 2;
        parity ^= parity >> 1;
        result.data[i] = static_cast<std::uint8_t>(i | ((parity & 1) << 7));
    }
    return result;
}

inline constexpr std::uint16_t iq2_indices[] = {
#include "detail/iq2xxs_grid.inc"
};
inline constexpr std::uint16_t iq1_indices[] = {
#include "detail/iq1s_grid.inc"
};
} // namespace detail

// Byte j (bits 8*j through 8*j+7) is coordinate j, signed for IQ1_S.
inline constexpr auto iq2xxs_grid = detail::expand<false>(detail::iq2_indices);
inline constexpr auto iq1s_grid = detail::expand<true>(detail::iq1_indices);
inline constexpr auto ksigns = detail::signs();
static_assert(iq2xxs_grid.size() == 256 && iq1s_grid.size() == 2048);
} // namespace sm86
