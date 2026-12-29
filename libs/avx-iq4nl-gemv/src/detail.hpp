// SPDX-License-Identifier: MIT
#pragma once

#include <iq4nl/iq4nl.hpp>

#include <bit>

namespace iq4nl::detail {

// Inline the normal-scale case in every kernel, including on CPUs without F16C.
inline float scale(std::uint16_t h) noexcept {
    const unsigned mag = h & 0x7fffu;
    const unsigned sign = static_cast<unsigned>(h & 0x8000u) << 16;
    if (mag < 0x400u) {
        const float f = static_cast<float>(mag) * 0x1p-24f;
        return sign ? -f : f;
    }
    const unsigned bias = mag < 0x7c00u ? 112u : 224u;
    return std::bit_cast<float>(sign | ((mag + (bias << 10)) << 13));
}

using Kernel = void(MatrixViewIQ4NL, const BlockQ8_0*, std::size_t, float*) noexcept;
Kernel avx2;
Kernel avx_vnni;

} // namespace iq4nl::detail
