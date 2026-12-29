#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace mxfp8 {

inline constexpr int hidden = 5120;
inline constexpr int intermediate = 1536;
inline constexpr int max_tokens = 8;
inline constexpr int block = 32;
inline constexpr int tile = 16;
inline constexpr std::size_t elements = hidden * intermediate;
inline constexpr std::size_t scales = elements / block;
inline constexpr std::size_t weight_bytes = 3 * (elements + scales);

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
static_assert(hidden % block == 0 && intermediate % block == 0 && block == 2 * tile);

namespace detail {
#if defined(__CUDA_ARCH__)
__device__ __forceinline__ float from_bits(std::uint32_t bits) noexcept {
    return __uint_as_float(bits);
}
#else
constexpr float from_bits(std::uint32_t bits) noexcept {
    return std::bit_cast<float>(bits);
}
#endif
} // namespace detail

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr float e4m3fn(std::uint8_t byte) noexcept {
    const unsigned mag = byte & 127u;
    const unsigned bits = mag == 127 ? 0x7fc00000u : (120u << 23) + (mag << 20);
    const float value = mag < 8 ? static_cast<float>(mag) * 0x1p-9f : detail::from_bits(bits);
    return (byte & 128u) ? -value : value;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr float e8m0(std::uint8_t byte) noexcept {
    if (byte == 0) return 0x1p-127f;
    return detail::from_bits(byte == 255 ? 0x7fc00000u : unsigned(byte) << 23);
}

// Gate and up are row major [I,H], with scales [I,H/32].
// Down is packed by 16-column strips, with one scale per two strips per row.
constexpr std::size_t down_index(int h, int i) noexcept {
    return (i / tile * hidden + h) * tile + i % tile;
}
constexpr std::size_t down_scale_index(int h, int i) noexcept {
    return i / block * hidden + h;
}

struct Matrix {
    std::span<const std::uint8_t> values;
    std::span<const std::uint8_t> exponents;
};

struct Weights {
    Matrix gate, up, down;
};

struct Problem {
    int tokens;
    std::span<const float> input;  // [tokens,H]
    Weights weights;
    std::span<float> output;       // [tokens,H]
};

constexpr std::size_t workspace_floats(int tokens) noexcept {
    return tokens >= 1 && tokens <= max_tokens ? std::size_t(tokens) * intermediate : 0;
}

// Exact view sizes. Writable views must be disjoint from all other views.
// On invalid arguments these functions return false without writing.
bool reference(const Problem& problem) noexcept;
bool fused(const Problem& problem) noexcept;
bool two_pass(const Problem& problem, std::span<float> workspace) noexcept;

} // namespace mxfp8
