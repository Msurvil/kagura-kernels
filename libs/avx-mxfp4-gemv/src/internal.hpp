// SPDX-License-Identifier: MIT
#pragma once

#include "mxfp4.hpp"

#include <array>
#include <bit>
#include <limits>

namespace mxfp4::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
inline constexpr std::array<float, 16> levels{
    0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

inline float scale(std::uint8_t e) noexcept {
    if (e == 255) return std::numeric_limits<float>::quiet_NaN();
    // 2^-127 is a binary32 subnormal.
    return std::bit_cast<float>(e == 0 ? 0x00400000u : std::uint32_t{e} << 23);
}

inline std::uint8_t choose_exponent(std::uint32_t max_abs_bits) noexcept {
    // OCP shared exponent = floor(log2(amax)) - floor(log2(6)).
    const auto biased = max_abs_bits >> 23;
    if (biased == 255) return 255;
    return static_cast<std::uint8_t>(biased > 2 ? biased - 2 : 0);
}

inline float inverse_scale(std::uint8_t e) noexcept {
    // Quantization only produces finite exponents 0..252 or the NaN sentinel.
    return std::bit_cast<float>((254u - e) << 23);
}

struct Kernels {
    void (*pack)(const float*, BlockMXFP4*, std::size_t blocks) noexcept;
    void (*unpack)(const BlockMXFP4*, float*, std::size_t blocks) noexcept;
    void (*gemv)(const BlockMXFP4*, const float*, float*, std::size_t rows,
                 std::size_t blocks_per_row, std::size_t m) noexcept;
};

extern const Kernels scalar;
#ifdef MXFP4_HAS_AVX2
extern const Kernels avx2;
#endif

}  // namespace mxfp4::detail
