#pragma once

#include <dual_moe/gemv.hpp>

#include "grid.hpp"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define MOE_INLINE static __device__ __forceinline__
#else
#include <bit>
#define MOE_INLINE static inline
#endif

namespace dual_moe::detail {

MOE_INLINE float from_bits(std::uint32_t bits) noexcept {
#if defined(__CUDACC__)
    return __uint_as_float(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

MOE_INLINE float e8m0(unsigned e) noexcept {
    // E8M0 has no zero or infinity. Its smallest power is subnormal in FP32.
    return from_bits(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23);
}

MOE_INLINE float e2m1(unsigned code) noexcept {
    // The 8 doubled magnitudes occupy consecutive nibbles, starting at bit 0.
    const unsigned mag = (0xc8643210u >> (4 * (code & 7))) & 15;
    const float half = from_bits(0x3f000000u | ((code & 8) << 28));
    return static_cast<float>(mag) * half;
}

MOE_INLINE float half_scale(const std::uint8_t* block) noexcept {
    const unsigned h = block[0] | (unsigned(block[1]) << 8);
#if defined(__CUDACC__)
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
#else
    const unsigned sign = (h & 0x8000u) << 16;
    const unsigned exp = (h >> 10) & 31;
    const unsigned mantissa = h & 1023;
    if (exp == 0) {
        return float(mantissa) * (sign ? -0x1p-24f : 0x1p-24f);
    }
    const unsigned biased = exp == 31 ? 255 : exp + 112;
    return from_bits(sign | (biased << 23) | (mantissa << 13));
#endif
}

// A warp covers two MX blocks per iteration. Each half warp consumes one
// contiguous 16-byte payload, sharing the scale without alignment assumptions.
template<bool Split, class Input>
MOE_INLINE float mx_lane(const std::uint8_t* row, Input x, int k, int lane) noexcept {
    const int byte = lane % 16;
    const int first = (lane / 16) * 32 + (Split ? byte : 2 * byte);
    float sum = 0;
    for (int col = 0; col < k; col += 64) {
        const auto* block = row + (col / 32 + lane / 16) * mx_bytes;
        const float d = e8m0(block[0]);
        const unsigned pair = block[1 + byte];
        sum += x[col + first] * (d * e2m1(pair));
        sum += x[col + first + (Split ? 16 : 1)] * (d * e2m1(pair >> 4));
    }
    return sum;
}

// One warp consumes a complete IQ1_S block, one eight-weight grid per lane.
template<class Input>
MOE_INLINE float iq_lane(const std::uint8_t* row, Input x, int k, int lane) noexcept {
    float sum = 0;
    for (int col = 0; col < k; col += iq_width) {
        const auto* block = row + (col / iq_width) * iq_bytes;
        const auto* high = block + 34 + 2 * (lane / 4);
        const unsigned h = high[0] | (unsigned(high[1]) << 8);
        const unsigned hi = (h >> (3 * (lane % 4))) & 7;
        const unsigned code = grid[(hi << 8) | block[2 + lane]];
        const float d = half_scale(block) * float(1 + 2 * ((h >> 12) & 7));
        const float offset = (h & 0x8000) ? -1.125f : -0.875f;
#if defined(__CUDACC__)
#pragma unroll
#endif
        for (int j = 0; j < 8; ++j) {
            const float trit = float((code >> (2 * j)) & 3) + offset;
            sum += x[col + 8 * lane + j] * (d * trit);
        }
    }
    return sum;
}

} // namespace dual_moe::detail

#undef MOE_INLINE
