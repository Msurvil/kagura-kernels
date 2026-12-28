// SPDX-License-Identifier: MIT
#pragma once

#include "avx_q80_gemv.hpp"

#include <bit>
#include <limits>

namespace q80::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct Kernels {
    bool (*quantize)(const float*, std::size_t, BlockQ8_0*) noexcept;
    std::int32_t (*integer_dot)(const BlockQ8_0&, const BlockQ8_0&) noexcept;
    float (*dot)(const BlockQ8_0*, const BlockQ8_0*, std::size_t) noexcept;
    void (*gemm)(MatrixViewQ8_0, MatrixViewQ8_0, float*, std::size_t) noexcept;
};

extern const Kernels scalar;
extern const Kernels avx2;
extern const Kernels vnni;

// Expand binary16 without assuming F16C, including negative scales.
inline float expand(std::uint16_t h) noexcept {
    // Quantized data almost always carries a positive normal scale.
    if (h - 0x400u < 0x7800u) [[likely]]
        return std::bit_cast<float>((static_cast<std::uint32_t>(h) << 13) + 0x38000000u);
    const std::uint32_t sign = (h & 0x8000u) << 16;
    const std::uint32_t mag = h & 0x7fffu;
    if (mag < 0x400u) [[unlikely]] {
        const float value = static_cast<float>(mag) * 0x1p-24f;
        return sign ? -value : value;
    }
    const auto bias = mag < 0x7c00u ? 0x38000000u : 0x70000000u;
    return std::bit_cast<float>(sign | ((mag << 13) + bias));
}

// Round a nonnegative finite scale in [2^-24, 65504] to nearest, ties to even.
inline std::uint16_t pack_scale(float d) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(d);
    if (bits < 0x38800000u) {
        const unsigned shift = 126u - (bits >> 23);
        const auto mantissa = (bits & 0x7fffffu) | 0x800000u;
        const auto half = mantissa >> shift;
        const auto remainder = mantissa - (half << shift);
        const auto midpoint = 1u << (shift - 1);
        return static_cast<std::uint16_t>(half + (remainder > midpoint ||
                                                   (remainder == midpoint && (half & 1))));
    }
    return static_cast<std::uint16_t>((bits - 0x38000000u + 0xfffu + ((bits >> 13) & 1)) >> 13);
}

inline constexpr float max_input = 65504.0f * 127.0f;

inline float set_scale(BlockQ8_0& dst, float peak) noexcept {
    if (peak == 0.0f) {
        dst.d = 0;
        return 0.0f;
    }
    const float d = peak / 127.0f;
    const float scale = d < 0x1p-24f ? 0x1p-24f : d;
    dst.d = pack_scale(scale);
    return 1.0f / scale;
}

}  // namespace q80::detail
