#pragma once

#include "avx_iq2xs/iq2xs.hpp"

#include <bit>
#include <cstring>
#include <limits>

namespace avx_iq2xs::detail {

constexpr bool valid_batch(std::size_t m) noexcept {
    return m >= 1 && m <= max_batch;
}

inline float half_value(std::uint16_t bits) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const auto exp = (bits >> 10) & 31u;
    const auto frac = bits & 1023u;
    if (exp == 0) {
        const float small = static_cast<float>(frac) * 0x1p-24f;
        return sign ? -small : small;
    }
    const auto exponent = exp == 31 ? 255u : exp + 112u;
    return std::bit_cast<float>(sign | (exponent << 23) | (frac << 13));
}

inline std::uint16_t load16(const std::byte* ptr) noexcept {
    std::uint16_t u;
    std::memcpy(&u, ptr, sizeof(u));
    if constexpr (std::endian::native == std::endian::big)
        u = static_cast<std::uint16_t>((u << 8) | (u >> 8));
    return u;
}

inline BlockIQ2XS load_block(const std::byte* ptr) noexcept {
    BlockIQ2XS block;
    std::memcpy(&block, ptr, sizeof(block));
    if constexpr (std::endian::native == std::endian::big) {
        block.d = load16(ptr);
        for (int i = 0; i < 32; ++i)
            block.qs[i] = load16(ptr + 2 + 2 * i);
    }
    return block;
}

constexpr int weight(std::uint16_t code, int lane) noexcept {
    const auto mag = static_cast<int>((iq2xs_grid[code & 511] >> (8 * lane)) & 255);
    return (ksigns[code >> 9] & (1 << lane)) ? -mag : mag;
}

constexpr int scale(const BlockIQ2XS& block, int group) noexcept {
    return (block.scales[group / 2] >> (4 * (group % 2))) & 15;
}

using Kernel = void(const MatrixView&, const BlockQ8K*, float*, std::size_t) noexcept;
Kernel scalar;
Kernel avx2;
Kernel avxvnni;

} // namespace avx_iq2xs::detail
