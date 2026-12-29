// SPDX-License-Identifier: MIT
#pragma once

#include <q3k/q3k.hpp>

#include <bit>
#include <cstring>

namespace q3k::detail {

using Kernel = void (*)(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void scalar(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void avx2(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void avxvnni(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
Kernel resolve(Backend) noexcept;

inline BlockQ3K load_block(const std::byte* p) noexcept {
    BlockQ3K result;
    std::memcpy(&result, p, sizeof(result));
    return result;
}

// Decode binary16 without requiring F16C on the baseline or SIMD paths.
inline float from_half(std::uint16_t h) noexcept {
    const auto sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const auto exp = (h >> 10) & 31u;
    const auto mant = h & 1023u;
    if (exp == 0) {
        return std::bit_cast<float>(sign | std::bit_cast<std::uint32_t>(
            static_cast<float>(mant) * 0x1p-24f));
    }
    const auto e = exp == 31 ? 255u : exp + 112u;
    return std::bit_cast<float>(sign | (e << 23) | (mant << 13));
}

inline int scale(const BlockQ3K& w, std::size_t g) noexcept {
    const int lo = (w.scales[g % 8] >> (4 * (g / 8))) & 15;
    const int hi = (w.scales[8 + g % 4] >> (2 * (g / 4))) & 3;
    return (lo | (hi << 4)) - 32;
}

inline int code(const BlockQ3K& w, std::size_t i) noexcept {
    const int lo = (w.qs[32 * (i / 128) + i % 32] >> (2 * ((i / 32) % 4))) & 3;
    const int high = (w.hmask[i % 32] >> (i / 32)) & 1;
    return lo + 4 * high - 4;
}

} // namespace q3k::detail
