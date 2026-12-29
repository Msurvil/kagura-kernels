#pragma once

#include "codebooks.hpp"

#include <bit>
#include <cstddef>
#include <cstring>

namespace vnni_iq::detail {

inline std::uint16_t load16(const std::byte* p) noexcept {
    std::uint16_t n;
    std::memcpy(&n, p, sizeof(n));
    if constexpr (std::endian::native == std::endian::big)
        return static_cast<std::uint16_t>((n << 8) | (n >> 8));
    return n;
}

inline std::uint32_t load32(const std::byte* p) noexcept {
    std::uint32_t n;
    std::memcpy(&n, p, sizeof(n));
    if constexpr (std::endian::native == std::endian::big)
        return load16(p) | (std::uint32_t{load16(p + 2)} << 16);
    return n;
}

// Exact binary16 widening without requiring F16C.
constexpr float half(std::uint16_t h) noexcept {
    const std::uint32_t sign = (h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 31u;
    const std::uint32_t frac = h & 1023u;
    if (exp == 0) {
        const float sub = static_cast<float>(frac) * 0x1p-24f;
        return sign ? -sub : sub;
    }
    const auto exponent = exp == 31 ? 255u : exp + 112u;
    return std::bit_cast<float>(sign | (exponent << 23) | (frac << 13));
}

// Pack lane 0 into the low byte, independently of host byte order.
template<std::size_t N>
consteval auto expand(const std::array<std::uint16_t, N>& codes,
                      std::array<int, 3> levels) {
    std::array<std::uint64_t, N> grid{};
    for (std::size_t i = 0; i < N; ++i) {
        const unsigned code = codes[i];
        std::uint64_t lanes = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const auto level = levels[(code >> (2 * j)) & 3];
            lanes |= static_cast<std::uint64_t>(level & 255) << (8 * j);
        }
        grid[i] = lanes;
    }
    return grid;
}

consteval auto make_signs() {
    std::array<std::uint64_t, 128> signs{};
    for (unsigned i = 0; i < signs.size(); ++i) {
        const unsigned mask = i | ((std::popcount(i) & 1u) << 7);
        for (unsigned j = 0; j < 8; ++j)
            signs[i] |= ((mask >> j) & 1 ? 255ull : 1ull) << (8 * j);
    }
    return signs;
}

alignas(64) inline constexpr auto iq2_grid = expand(iq2_codes, {8, 25, 43});
alignas(64) inline constexpr auto iq1_grid = expand(iq1_codes, {-1, 0, 1});
alignas(64) inline constexpr auto iq2_signs = make_signs();

constexpr int lane(std::uint64_t word, unsigned j) noexcept {
    return std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(word >> (8 * j)));
}

} // namespace vnni_iq::detail
