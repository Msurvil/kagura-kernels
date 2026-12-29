#pragma once

#include <mla/pack.hpp>
#include <bit>

#if defined(__CUDACC__)
#define MLA_INLINE static __device__ __forceinline__
#else
#define MLA_INLINE static constexpr
#endif

namespace mla::detail {

MLA_INLINE std::uint32_t bits(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    return std::bit_cast<std::uint32_t>(x);
#endif
}

MLA_INLINE float from_bits(std::uint32_t x) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(x);
#else
    return std::bit_cast<float>(x);
#endif
}

MLA_INLINE float finite_or_zero(float x) noexcept {
    const auto raw = bits(x);
    // All-ones exponent means NaN or infinity. Select with an integer mask
    // to preserve signed zero and allow vectorized reductions.
    const unsigned mask = 0u - static_cast<unsigned>((raw & 0x7f800000u) != 0x7f800000u);
    return from_bits(raw & mask);
}

MLA_INLINE float scale(float peak, float limit) noexcept {
    if (peak == 0.0f) return 1.0f;
    const float s = peak / limit;
    return s == 0.0f ? from_bits(1) : s;
}

// Both formats have a contiguous positive code space, including subnormals.
// At the offset below, one binary32 ULP equals one target subnormal step.
template<int Exponent, int Mantissa, unsigned MaxCode>
MLA_INLINE std::uint8_t encode(float x) noexcept {
    constexpr unsigned bias = (1u << (Exponent - 1)) - 1;
    constexpr unsigned shift = 23 - Mantissa;
    constexpr unsigned min_normal = (128u - bias) << 23;
    constexpr unsigned offset = (128u - bias + shift) << 23;
    constexpr unsigned sign_bit = 1u << (Exponent + Mantissa);
    const unsigned sign = (bits(x) >> 31) * sign_bit;
    const unsigned magnitude = bits(x) & 0x7fffffffu;
    const unsigned subnormal = bits(from_bits(magnitude) + from_bits(offset)) - offset;

    // Add half an output ULP minus one, plus the retained LSB for ties to even.
    const unsigned value = magnitude - ((127u - bias) << 23);
    const unsigned rounded = (value + (1u << (shift - 1)) - 1u + ((value >> shift) & 1u)) >> shift;
    const unsigned normal = rounded > MaxCode ? MaxCode : rounded;
    const unsigned code = magnitude < min_normal ? subnormal : normal;
    return static_cast<std::uint8_t>(sign | code);
}

MLA_INLINE std::uint8_t fp8(float x) noexcept { return encode<4, 3, 126>(x); }
MLA_INLINE std::uint8_t fp4(float x) noexcept { return encode<2, 1, 7>(x); }

// base is normalized. Subtract the distance to the end so that adding a
// small row index is safe even for capacities near UINT32_MAX.
MLA_INLINE std::uint32_t advance(std::uint32_t base, std::uint32_t delta,
                                 std::uint32_t capacity) noexcept {
    if (delta >= capacity) delta %= capacity;
    const auto tail = capacity - base;
    return delta >= tail ? delta - tail : base + delta;
}

} // namespace mla::detail

#undef MLA_INLINE
