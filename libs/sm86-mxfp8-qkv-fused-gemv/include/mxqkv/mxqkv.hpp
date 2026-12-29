#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace mxqkv {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
inline constexpr int max_m = 8;
inline constexpr int k = 5120;
inline constexpr int nq = 4096;
inline constexpr int nkv = 1024;
inline constexpr int rows = nq + 2 * nkv;
inline constexpr int block_size = 32;
inline constexpr int blocks_per_row = k / block_size;
inline constexpr std::size_t value_count = rows * k;
inline constexpr std::size_t scale_count = rows * blocks_per_row;

// All spans are row-major. Stack the weight rows in Q, K, V order.
// Outputs must be disjoint from each other and the input planes.
struct Gemv {
    int m;
    std::span<const std::uint8_t> values; // [rows, k]
    std::span<const std::uint8_t> scales; // [rows, blocks_per_row]
    std::span<const float> x;             // [m, k]
    std::span<float> q;                   // [m, nq]
    std::span<float> key;                 // [m, nkv]
    std::span<float> v;                   // [m, nkv]

    [[nodiscard]] constexpr bool valid() const noexcept {
        if (m < 1 || m > max_m) {
            return false;
        }
        const auto count = static_cast<std::size_t>(m);
        return values.size() >= value_count && scales.size() >= scale_count &&
               x.size() >= count * k && q.size() >= count * nq &&
               key.size() >= count * nkv && v.size() >= count * nkv;
    }
};

// OCP E4M3fn has two signed zeros, finite exponent-15 values and two NaNs.
[[nodiscard]] constexpr float e4m3fn(std::uint8_t code) noexcept {
    const unsigned exponent = (code >> 3) & 15u;
    const unsigned fraction = code & 7u;
    const float sign = (code & 128u) ? -1.0f : 1.0f;
    if (exponent == 15 && fraction == 7) {
        return std::bit_cast<float>((code & 128u) ? 0xffc00000u : 0x7fc00000u);
    }
    if (exponent == 0) {
        return sign * static_cast<float>(fraction) / 512.0f;
    }
    return sign * static_cast<float>((8u + fraction) << exponent) / 1024.0f;
}

[[nodiscard]] float e8m0(std::uint8_t code) noexcept;

// FP32 host oracle. Returns false for invalid dimensions or short spans,
// without touching any output. No heap allocation.
[[nodiscard]] bool reference(const Gemv& problem) noexcept;

} // namespace mxqkv
