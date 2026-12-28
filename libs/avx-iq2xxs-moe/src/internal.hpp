// SPDX-License-Identifier: MIT
#pragma once

#include <iq2xxs/iq2xxs.hpp>

#include <cstring>

namespace iq2xxs::detail {

inline float half_to_float(std::uint16_t h) noexcept {
    const std::uint32_t sign = (h & 0x8000u) << 16;
    const std::uint32_t exponent = (h >> 10) & 31u;
    const std::uint32_t fraction = h & 1023u;
    if (exponent == 0) {
        const float magnitude = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -magnitude : magnitude;
    }
    const auto biased = exponent == 31 ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (biased << 23) | (fraction << 13));
}

// qs may be only 2-byte aligned. Use fixed-size copies for the two words.
inline std::uint32_t word(const std::uint16_t* p) noexcept {
    std::uint32_t value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

inline float subscale(float d, std::uint32_t control) noexcept {
    return d * (0.5f + static_cast<float>(control >> 28)) * 0.25f;
}

using Gemv = void (*)(MatrixView, const BlockQ8*, float*, std::size_t) noexcept;
using Quantize = void (*)(const float*, BlockQ8*, std::size_t) noexcept;

struct Kernels {
    Gemv gemv;
    Quantize quantize;
};

void scalar_gemv(MatrixView, const BlockQ8*, float*, std::size_t) noexcept;
void scalar_quantize(const float*, BlockQ8*, std::size_t) noexcept;
void avx2_gemv(MatrixView, const BlockQ8*, float*, std::size_t) noexcept;
void avx2_quantize(const float*, BlockQ8*, std::size_t) noexcept;
void vnni_gemv(MatrixView, const BlockQ8*, float*, std::size_t) noexcept;
Kernels kernels(Backend) noexcept;

} // namespace iq2xxs::detail
