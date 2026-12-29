// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__CUDA__)
#define MXFP8_INLINE __host__ __device__ __forceinline__
#else
#define MXFP8_INLINE inline
#endif

namespace mxfp8::detail {

// Form the unsigned BF16 encoding, with a signed, unbounded biased exponent.
// For E4M3 subnormals 1..7 the normalized encodings relative to 2^-9,
// in units of 32 BF16 bit patterns, are 0, 4, 6, 8, 9, 10, 11.
MXFP8_INLINE constexpr unsigned bf16_bits(unsigned code, int scale) noexcept {
    const unsigned sign = (code & 0x80u) << 8;
    const unsigned mag = code & 0x7fu;
    int bits = (scale - 7) * 128 + static_cast<int>(mag) * 16;
    if (mag < 8) {
        const unsigned nibble = (0xba986400u >> (mag * 4)) & 15u;
        bits = (scale - 9) * 128 + static_cast<int>(nibble) * 32;
    }
    if (scale == 255 || mag == 127) return sign | 0x7fc0u;
    if (!mag) return sign;
    if (bits < 128) {
        // Restore the hidden bit and shift 1..10 places, ties to even.
        const unsigned biased = static_cast<unsigned>(bits + 9 * 128);
        const unsigned shift = 10 - (biased >> 7);
        const unsigned sig = 128u | (biased & 127u);
        const unsigned half = 1u << (shift - 1);
        return sign | ((sig + half - 1u + ((sig >> shift) & 1u)) >> shift);
    }
    return sign | (bits >= 0x7f80 ? 0x7f80u : static_cast<unsigned>(bits));
}

// Two adjacent E4M3 bytes -> one packed BF16x2 MMA operand.
MXFP8_INLINE constexpr std::uint32_t pair_bf16(std::uint32_t bytes, int scale) noexcept {
    return bf16_bits(bytes, scale) | (bf16_bits(bytes >> 8, scale) << 16);
}

// With signs stripped, adding 120 sets a byte's top bit iff mag >= 8,
// and adding one sets it iff mag == 127. Neither addition carries across bytes.
MXFP8_INLINE constexpr unsigned exceptions(unsigned bytes) noexcept {
    const unsigned mag = bytes & 0x7f7f7f7fu;
    return (~(mag + 0x78787878u) | (mag + 0x01010101u)) & 0x80808080u;
}

MXFP8_INLINE constexpr unsigned normal_pair(unsigned bytes, unsigned bias) noexcept {
    const unsigned spread = (bytes & 0xffu) | ((bytes & 0xff00u) << 8);
    const unsigned signs = (spread & 0x00800080u) << 8;
    return signs | (bias + ((spread & 0x007f007fu) << 4));
}

template<class FourWords>
MXFP8_INLINE constexpr FourWords convert8(unsigned lo, unsigned hi, int scale) noexcept {
    // All eight BF16 exponents are in [1,254] on this path. A single
    // integer addition rebiases two lanes without cross-lane carries.
    if (scale >= 7 && scale <= 246 && !(exceptions(lo) | exceptions(hi))) {
        const unsigned bias = static_cast<unsigned>(scale - 7) * 0x00800080u;
        return {normal_pair(lo, bias), normal_pair(lo >> 16, bias),
                normal_pair(hi, bias), normal_pair(hi >> 16, bias)};
    }
    return {pair_bf16(lo, scale), pair_bf16(lo >> 16, scale),
            pair_bf16(hi, scale), pair_bf16(hi >> 16, scale)};
}

}  // namespace mxfp8::detail

#undef MXFP8_INLINE
