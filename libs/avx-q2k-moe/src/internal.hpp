// SPDX-License-Identifier: MIT
#pragma once

#include "avx_q2k_moe/q2k.hpp"

#include <bit>
#include <cstring>
#include <limits>

namespace q2k::detail {

static_assert(std::endian::native == std::endian::little, "Q2_K requires little-endian storage");
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline float from_half(std::uint16_t h) noexcept {
    const auto sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const auto magnitude = static_cast<std::uint32_t>(h & 0x7fffu);
    if (magnitude < 1024) {
        const float value = static_cast<float>(magnitude) * 0x1p-24f;
        return sign ? -value : value;
    }
    const auto bias = magnitude >= 0x7c00u ? 224u : 112u;
    return std::bit_cast<float>(sign | ((magnitude << 13) + (bias << 23)));
}

inline float load_half(const std::byte* p) noexcept {
    std::uint16_t bits;
    std::memcpy(&bits, p, sizeof(bits));
    return from_half(bits);
}

inline float contribution(float d, float dmin, int dot, int offset, float xscale) noexcept {
    return xscale * (d * static_cast<float>(dot) - dmin * static_cast<float>(offset));
}

using Kernel = void (*)(const MatrixView&, const BlockQ8K*, std::size_t, float*) noexcept;
void scalar(const MatrixView&, const BlockQ8K*, std::size_t, float*) noexcept;
void avx2(const MatrixView&, const BlockQ8K*, std::size_t, float*) noexcept;
void avx_vnni(const MatrixView&, const BlockQ8K*, std::size_t, float*) noexcept;
Kernel resolve(Backend backend) noexcept;

}  // namespace q2k::detail
