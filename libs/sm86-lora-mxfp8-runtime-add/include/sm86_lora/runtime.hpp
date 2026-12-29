#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

namespace sm86_lora {

inline constexpr int K = 5120;
inline constexpr int N = 5120;
inline constexpr int block_size = 32;
inline constexpr int blocks_per_row = K / block_size;
inline constexpr int max_batch = 8;
inline constexpr int max_rank = 64;
inline constexpr std::size_t weight_bytes = N * K;
inline constexpr std::size_t scale_bytes = N * blocks_per_row;

// All matrices are contiguous, row major. The caller owns every buffer.
struct Layer {
    int m;
    const float* x;               // [m, K]
    const std::uint8_t* weights;   // E4M3FN [N, K]
    const std::uint8_t* scales;    // E8M0   [N, K / 32]
    float* y;                     // [m, N], disjoint from inputs
};

// Value-initialize with {} to disable. A zero multiplier also bypasses the add.
struct Adapter {
    const float* a;               // [rank, K]
    const float* b;               // [N, rank]
    int rank;
    float scale;
};

[[nodiscard]] constexpr bool valid(const Layer& layer) noexcept {
    return layer.m >= 1 && layer.m <= max_batch && layer.x && layer.weights &&
           layer.scales && layer.y;
}

[[nodiscard]] constexpr bool valid(const Adapter& adapter) noexcept {
    const int r = adapter.rank;
    return r == 0 || ((r == 8 || r == 16 || r == 32 || r == 64) &&
                      adapter.a && adapter.b &&
                      (std::bit_cast<std::uint32_t>(adapter.scale) & 0x7fffffffU) < 0x7f800000U);
}

[[nodiscard]] constexpr std::size_t workspace_elements(int m) noexcept {
    return m >= 1 && m <= max_batch ? static_cast<std::size_t>(m * max_rank) : 0;
}

// E4M3FN has signed zeros, subnormals, a finite exponent-15 range, and two NaNs.
[[nodiscard]] constexpr float decode_e4m3(std::uint8_t code) noexcept {
    const unsigned magnitude = code & 0x7fU;
    if (magnitude == 0x7fU) return std::bit_cast<float>(0x7fc00000U);
    const float value = magnitude < 8
        ? static_cast<float>(magnitude) * 0x1p-9f
        : std::bit_cast<float>((120U << 23) + (magnitude << 20));
    return (code & 0x80U) ? -value : value;
}

[[nodiscard]] constexpr float decode_e8m0(std::uint8_t code) noexcept {
    // Exponent zero encodes 2^-127, a subnormal in FP32.
    if (code == 0) return std::bit_cast<float>(0x00400000U);
    if (code == 255) return std::bit_cast<float>(0x7fc00000U);
    return std::bit_cast<float>(static_cast<std::uint32_t>(code) << 23);
}

// Serial FP32 oracle. Invalid arguments return false before any output is written.
[[nodiscard]] bool reference(Layer layer, Adapter adapter = {}) noexcept;

} // namespace sm86_lora
