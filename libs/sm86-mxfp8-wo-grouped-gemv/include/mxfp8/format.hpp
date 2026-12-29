// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace mxfp8 {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

#if defined(__CUDA_ARCH__)
#define MXFP8_INLINE __device__ __forceinline__
#else
#define MXFP8_INLINE constexpr
#endif

namespace detail {
MXFP8_INLINE float from_bits(std::uint32_t bits) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

MXFP8_INLINE std::uint32_t to_bits(float value) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(value);
#else
    return std::bit_cast<std::uint32_t>(value);
#endif
}
} // namespace detail

// Bias 7. Exponent 15 still encodes finite values through magnitude 0x7e.
MXFP8_INLINE float e4m3fn(std::uint8_t byte) noexcept {
    const std::uint32_t mag = byte & 0x7fu;
    const std::uint32_t sign = (byte & 0x80u) << 24;
    // For exponent zero, synthesize (1 + fraction) * 2^-6 and
    // subtract the implicit one. Insert the sign last to preserve -0.
    const std::uint32_t tiny = static_cast<std::uint32_t>(mag < 8) * 0x3c800000u;
    const std::uint32_t nan = static_cast<std::uint32_t>(mag == 127) * 0x7f800000u;
    const std::uint32_t bits = (mag << 20) + 0x3c000000u + (tiny & 0x00800000u);
    const float value = detail::from_bits(bits) - detail::from_bits(tiny);
    // Insert the NaN exponent after subtraction to keep even 0x7f and 0xff
    // constant-evaluable without performing arithmetic on a NaN.
    return detail::from_bits(detail::to_bits(value) | nan | sign);
}

// Bias 127. Code 0 represents 2^-127 and code 255 represents NaN.
MXFP8_INLINE float e8m0(std::uint8_t byte) noexcept {
    const std::uint32_t exponent = byte;
    const std::uint32_t special = static_cast<std::uint32_t>(exponent - 1u >= 254u);
    return detail::from_bits((exponent << 23) | (special << 22));
}

#undef MXFP8_INLINE
} // namespace mxfp8
