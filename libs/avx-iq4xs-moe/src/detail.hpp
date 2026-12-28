// SPDX-License-Identifier: MIT
#pragma once

#include <avx_iq4xs_moe/iq4xs.hpp>
#include <bit>
#include <cstring>
#include <limits>

namespace iq4xs::detail {
static_assert(std::endian::native == std::endian::little);
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

inline float half_to_float(std::uint16_t bits) noexcept {
    const unsigned sign = unsigned(bits & 0x8000u) << 16;
    const unsigned exponent = (bits >> 10) & 31u;
    const unsigned fraction = bits & 1023u;
    if (exponent == 0) {
        const float magnitude = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -magnitude : magnitude;
    }
    const unsigned e = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(sign | (e << 23) | (fraction << 13));
}

inline int scale(const BlockIQ4XS& block, unsigned group) noexcept {
    const unsigned lo = (block.scales_l[group / 2] >> (4 * (group % 2))) & 15u;
    const unsigned hi = (block.scales_h >> (2 * group)) & 3u;
    return static_cast<int>(lo | (hi << 4)) - 32;
}

// Byte views may be unaligned and need not contain live BlockIQ4XS objects.
inline BlockIQ4XS load_block(const std::byte* p) noexcept {
    BlockIQ4XS block;
    std::memcpy(&block, p, sizeof block);
    return block;
}

using Kernel = void (*)(MatrixView, const BlockQ8K*, float*, std::size_t) noexcept;
void scalar(MatrixView, const BlockQ8K*, float*, std::size_t) noexcept;
void avx2(MatrixView, const BlockQ8K*, float*, std::size_t) noexcept;
void vnni(MatrixView, const BlockQ8K*, float*, std::size_t) noexcept;
Kernel resolve(Backend backend) noexcept;
} // namespace iq4xs::detail
