// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace wkv {

inline constexpr int input_size = 1280;
inline constexpr int hidden_size = 5120;
inline constexpr int max_tokens = 8;
inline constexpr int block_size = 32;
inline constexpr int blocks_per_row = input_size / block_size;
inline constexpr int weight_count = hidden_size * input_size;
inline constexpr int scale_count = hidden_size * blocks_per_row;
inline constexpr float default_epsilon = 1.0e-5f;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// E4M3fn has two NaNs and no infinity. Preserve the sign of zero.
[[nodiscard]] constexpr float e4m3fn(std::uint8_t byte) noexcept {
    const std::uint32_t sign = (byte & 128u) << 24;
    const std::uint32_t exponent = (byte >> 3) & 15u;
    const std::uint32_t fraction = byte & 7u;
    if ((byte & 127u) == 127u) {
        return std::bit_cast<float>(0x7fc00000u);
    }
    if (exponent == 0) {
        const float value = static_cast<float>(fraction) * 0x1p-9f;
        return sign ? -value : value;
    }
    return std::bit_cast<float>(sign | ((exponent + 120u) << 23) | (fraction << 20));
}

// E8M0 has bias 127. Code zero denotes 2^-127, a binary32 subnormal.
[[nodiscard]] constexpr float e8m0(std::uint8_t byte) noexcept {
    const std::uint32_t bits = byte == 0 ? 0x00400000u :
                               byte == 255 ? 0x7fc00000u :
                               static_cast<std::uint32_t>(byte) << 23;
    return std::bit_cast<float>(bits);
}

struct Tables {
    float values[256]{};
    float scales[256]{};

    constexpr Tables() noexcept {
        for (int i = 0; i < 256; ++i) {
            values[i] = e4m3fn(static_cast<std::uint8_t>(i));
            scales[i] = e8m0(static_cast<std::uint8_t>(i));
        }
    }
};

inline constexpr Tables tables{};

// Row-major views. The CUDA path additionally requires 16-byte aligned codes.
struct Weights {
    std::span<const std::uint8_t> codes;   // [hidden_size, input_size]
    std::span<const std::uint8_t> scales;  // [hidden_size, blocks_per_row]
};

struct Request {
    int tokens;
    Weights weights;
    std::span<const float> input;     // [tokens, input_size]
    std::span<const float> gate;      // [tokens, hidden_size], sigmoid logits
    std::span<const float> residual;  // [tokens, hidden_size]
    std::span<float> output;          // [tokens, hidden_size], disjoint from inputs
    float epsilon = default_epsilon;
};

enum class Status { success, invalid_tokens, invalid_epsilon, invalid_buffer, overlap };

[[nodiscard]] Status validate(const Request& request) noexcept;
// The output doubles as temporary projection storage. All CPU calls are allocation-free.
[[nodiscard]] Status reference(const Request& request) noexcept;
[[nodiscard]] Status fused(const Request& request) noexcept;
[[nodiscard]] Status separate(const Request& request, std::span<float> expanded) noexcept;

}  // namespace wkv
