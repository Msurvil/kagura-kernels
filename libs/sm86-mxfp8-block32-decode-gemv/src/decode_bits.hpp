#pragma once

namespace mxfp8::detail {

// Map E8M0 zero to the binary32 subnormal 2^-127 and 255 to a quiet NaN.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr unsigned scale_bits(unsigned e) noexcept {
    return (e << 23) | ((e == 0 || e == 255) ? 0x400000u : 0u);
}

// Embed the low byte into binary32 with a bias of 127 instead of 7.
// Multiplication by 2^120 restores the value, even for subnormals.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr unsigned embedded_bits(unsigned byte) noexcept {
    const unsigned mag = byte & 127u;
    return ((byte & 128u) << 24) | (mag == 127u ? 0x7fc00000u : mag << 20);
}

} // namespace mxfp8::detail
