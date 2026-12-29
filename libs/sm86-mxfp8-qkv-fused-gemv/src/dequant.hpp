#pragma once

#include <bit>
#include <cstdint>

#if defined(__CUDACC__)
#define MXQKV_INLINE __host__ __device__ __forceinline__
#else
#define MXQKV_INLINE inline
#endif

namespace mxqkv::detail {

MXQKV_INLINE float from_bits(std::uint32_t bits) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

// Put the E4M3 fields at the FP32 field boundaries. The exponent bias
// difference is 120, including for subnormals (requires gradual underflow).
// Exponent 15 is finite except when all three fraction bits are set.
MXQKV_INLINE float element(std::uint32_t byte) noexcept {
    const auto mag = byte & 0x7fu;
    const auto sign = (byte & 0x80u) << 24;
    const auto nan = (0u - static_cast<unsigned>(mag == 0x7fu)) & 0x7fc00000u;
    return from_bits(sign | (mag << 20) | nan) * 0x1p120f;
}

// E8M0 already has bias 127. Bit 22 gives 2^-127 for code 0 and
// quiets the infinity encoding for code 255.
MXQKV_INLINE float scale(std::uint32_t byte) noexcept {
    const auto special = static_cast<unsigned>(((byte + 1u) & 255u) < 2u);
    return from_bits((byte << 23) | (special << 22));
}

} // namespace mxqkv::detail

#undef MXQKV_INLINE
