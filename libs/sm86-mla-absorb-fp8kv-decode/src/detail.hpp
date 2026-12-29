// SPDX-License-Identifier: MIT
#pragma once

#include "mla_fp8/mla.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace mla_fp8::detail {

inline void require(bool ok) {
    if (!ok) throw std::invalid_argument("invalid MLA shape, buffer or cache value");
}

inline bool valid_block(int block) noexcept {
    return block >= 32 && block <= d_c && (block & (block - 1)) == 0;
}

inline float from_e4m3(std::uint8_t x) noexcept {
    const unsigned magnitude = x & 127u;
    const unsigned sign = (x & 128u) << 24;
    // Normal exponents differ by 127 - 7. Code 0x7e is finite (448).
    unsigned bits = (magnitude << 20) + (120u << 23);
    if (magnitude < 8) bits = std::bit_cast<unsigned>(magnitude * 0x1p-9f);
    if (magnitude == 127) bits = 0x7fc00000u;
    return std::bit_cast<float>(sign | bits);
}

inline void unpack_row(const std::uint8_t* data, const float* scales,
                       int width, int block, int token, float* out) noexcept {
    const int stride = std::min(width, block);
    data += token * width;
    scales += token * (width / stride);
    for (int base = 0; base < width; base += stride) {
        const float scale = *scales++;
        for (int i = base; i < base + stride; ++i)
            out[i] = from_e4m3(data[i]) * scale;
    }
}

} // namespace mla_fp8::detail
