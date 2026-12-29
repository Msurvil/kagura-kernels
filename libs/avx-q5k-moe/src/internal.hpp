// SPDX-License-Identifier: MIT
#pragma once

#include <q5k/q5k.hpp>

#include <bit>
#include <cstring>

namespace q5k::detail {

static_assert(std::endian::native == std::endian::little, "Q5_K requires little-endian storage");

template<class T>
inline T load(const std::byte* p) noexcept {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

// Nonzero normal half values take the common path in the matrix kernels.
inline float half(std::uint16_t bits) noexcept {
    const std::uint32_t magnitude = bits & 0x7fffu;
    const auto sign = std::uint32_t(bits & 0x8000u) << 16;
    if (magnitude < 0x400) {
        const float value = static_cast<float>(magnitude) * 0x1p-24f;
        return sign ? -value : value;
    }
    const auto bias = magnitude >= 0x7c00 ? 0x70000000u : 0x38000000u;
    return std::bit_cast<float>(sign | ((magnitude << 13) + bias));
}

struct Factors {
    std::uint8_t scales[8];
    std::uint8_t mins[8];
};

// Four byte lanes at once. The high two bits of each of the first eight
// bytes extend the corresponding low or high nibble in the final four.
inline Factors factors(const std::byte* block) noexcept {
    const auto a = load<std::uint32_t>(block + 4);
    const auto b = load<std::uint32_t>(block + 8);
    const auto c = load<std::uint32_t>(block + 12);
    const std::uint32_t words[] = {
        a & 0x3f3f3f3fu, (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u),
        b & 0x3f3f3f3fu, ((c >> 4) & 0x0f0f0f0fu) | ((b >> 2) & 0x30303030u)
    };
    return std::bit_cast<Factors>(words);
}

inline int code(const BlockQ5K& w, int g, int lane) noexcept {
    const int pair = w.qs[(g / 2) * 32 + lane];
    return ((pair >> (4 * (g % 2))) & 15) | (((w.qh[lane] >> g) & 1) << 4);
}

using Kernel = void (*)(const MatrixView&, std::size_t, const BlockQ8K*, float*) noexcept;
void scalar(const MatrixView&, std::size_t, const BlockQ8K*, float*) noexcept;
void avx2(const MatrixView&, std::size_t, const BlockQ8K*, float*) noexcept;
void avx_vnni(const MatrixView&, std::size_t, const BlockQ8K*, float*) noexcept;
Kernel resolve(Backend) noexcept;
void dequant_block(const BlockQ5K&, float*) noexcept;

}  // namespace q5k::detail
