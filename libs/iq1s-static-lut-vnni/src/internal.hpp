// SPDX-License-Identifier: MIT
#pragma once

#include <iq1s/iq1s.hpp>
#include <bit>

namespace iq1s::detail {

inline float from_half(std::uint16_t bits) noexcept {
    const unsigned sign = (bits & 0x8000u) << 16;
    const unsigned exp = (bits >> 10) & 31u;
    const unsigned mantissa = bits & 1023u;
    if (exp == 0) {
        const float f = float(mantissa) * 0x1p-24f;
        return sign ? -f : f;
    }
    const unsigned exponent = exp == 31 ? 255 : exp + 112;
    return std::bit_cast<float>(sign | (exponent << 23) | (mantissa << 13));
}

using Matvec = void (*)(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void avx2_baseline(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void avx2_deferred(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void vnni_baseline(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
void vnni_deferred(MatrixView, std::size_t, const BlockQ8K*, float*) noexcept;
Matvec resolve(Kernel kernel) noexcept;

} // namespace iq1s::detail
