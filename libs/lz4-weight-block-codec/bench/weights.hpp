// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace samples {

enum class Format { BF16, FP16, FP32, INT8 };

constexpr std::size_t width(Format f) {
    return f == Format::FP32 ? 4u : (f == Format::INT8 ? 1u : 2u);
}

// Round the finite, small-amplitude samples below to binary16, including subnormals.
inline std::uint32_t half_bits(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto magnitude = bits & 0x7fffffffu;
    if (magnitude < 0x38800000u) {
        return sign | static_cast<std::uint32_t>(std::nearbyint(std::abs(value) * 0x1p24f));
    }
    return sign | ((magnitude - 0x38000000u + 0xfffu + ((magnitude >> 13) & 1u)) >> 13);
}

inline std::vector<std::uint8_t> weights(Format format, std::size_t bytes) {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
    std::mt19937 rng(0x4c345731u);
    const auto stride = width(format);
    std::vector<std::uint8_t> data(bytes);
    for (std::size_t pos = 0; pos + stride <= bytes; pos += stride) {
        // Twelve centered uniform draws approximate N(0, (1/64)^2).
        std::int32_t sum = -6 * 0xffffff;
        for (int i = 0; i < 12; ++i) sum += static_cast<std::int32_t>(rng() >> 8);
        const auto value = static_cast<float>(sum) * 0x1p-30f;
        auto bits = std::bit_cast<std::uint32_t>(value);
        switch (format) {
        case Format::BF16:
            bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
            break;
        case Format::FP16:
            bits = half_bits(value);
            break;
        case Format::FP32:
            break;
        case Format::INT8:
            bits = static_cast<std::uint8_t>(std::clamp(std::lround(value * 2048), -128L, 127L));
            break;
        }
        for (std::size_t i = 0; i < stride; ++i)
            data[pos + i] = static_cast<std::uint8_t>(bits >> (8 * i));
    }
    return data;
}

} // namespace samples
