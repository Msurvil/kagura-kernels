// SPDX-License-Identifier: MIT
#pragma once

#include <avx_iq1m/iq1m.hpp>
#include <bit>
#include <cstdint>

namespace avx_iq1m::detail {

inline float from_half(std::uint16_t h) noexcept {
    const unsigned exponent = (h >> 10) & 31u;
    const unsigned fraction = h & 1023u;
    if (exponent == 0) {
        return (h & 0x8000u ? -0x1p-24f : 0x1p-24f) * static_cast<float>(fraction);
    }
    const unsigned e = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(((h & 0x8000u) << 16) | (e << 23) | (fraction << 13));
}

// Eight bytes are four little-endian words. Each high nibble belongs to d.
inline float block_scale(const std::uint8_t* scales) noexcept {
    return from_half(static_cast<std::uint16_t>((scales[1] >> 4) | (scales[3] & 0xf0u) |
                     ((scales[5] & 0xf0u) << 4) | ((scales[7] & 0xf0u) << 8)));
}

inline unsigned scale_code(const std::uint8_t* scales, unsigned group) noexcept {
    const auto* word = scales + 2 * (group / 4);
    return ((word[0] | (static_cast<unsigned>(word[1]) << 8)) >> (3 * (group % 4))) & 7;
}

inline const std::uint8_t* row_ptr(MatrixView w, std::size_t row) noexcept {
    return reinterpret_cast<const std::uint8_t*>(w.bytes.data() + row * w.stride_bytes);
}

using Kernel = void (*)(MatrixView, const BlockQ8K*, float*, std::size_t) noexcept;
void scalar(MatrixView, const BlockQ8K*, float*, std::size_t) noexcept;
void avx2(MatrixView, const BlockQ8K*, float*, std::size_t) noexcept;
void avx_vnni(MatrixView, const BlockQ8K*, float*, std::size_t) noexcept;

} // namespace avx_iq1m::detail
