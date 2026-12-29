// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace qgemv {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

float half_to_float(std::uint16_t value) noexcept {
    const unsigned exponent = (value >> 10) & 31u;
    const unsigned fraction = value & 1023u;
    if (exponent == 0) {
        const float magnitude = static_cast<float>(fraction) * 0x1p-24f;
        return (value & 0x8000u) ? -magnitude : magnitude;
    }
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
    const std::uint32_t biased = exponent == 31 ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (biased << 23) | (fraction << 13));
}

std::uint16_t float_to_half(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const unsigned exponent = (bits >> 23) & 255u;
    const unsigned fraction = bits & 0x7fffffu;
    if (exponent == 255 && fraction) {
        return static_cast<std::uint16_t>(sign | 0x7e00u);  // Quiet NaN.
    }
    if (exponent > 142) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exponent < 102) return sign;

    // Round to nearest, ties to even. Carry can promote a subnormal to normal
    // or overflow the largest normal to infinity.
    const bool subnormal = exponent < 113;
    const unsigned shift = subnormal ? 126 - exponent : 13;
    const unsigned significand = subnormal ? fraction | 0x800000u : fraction;
    const unsigned base = subnormal ? 0 : (exponent - 112) << 10;
    const unsigned tie = (significand >> shift) & 1u;
    const unsigned rounded = (significand + (1u << (shift - 1)) - 1u + tie) >> shift;
    return static_cast<std::uint16_t>(sign | (base + rounded));
}

namespace {

template<class Weight>
bool quantize_weights(const float* src, Weight* dst, std::size_t count) noexcept {
    if (!src || !dst || !detail::valid_count(count)) return false;
    constexpr bool five_bits = std::is_same_v<Weight, BlockQ5_1>;
    constexpr int levels = five_bits ? 31 : 15;
    for (std::size_t b = 0; b < count / QK; ++b, src += QK) {
        const auto [minimum, maximum] = std::minmax_element(src, src + QK);
        const float d = (*maximum - *minimum) / levels;
        Weight w{};
        w.d = float_to_half(d);
        w.m = float_to_half(*minimum);
        if (w.d != 0) {
            const float inv_d = 1.0f / d;
            for (std::size_t i = 0; i < QK; ++i) {
                const float scaled = (src[i] - *minimum) * inv_d;
                const auto q = static_cast<unsigned>(std::clamp(scaled + 0.5f, 0.0f, float(levels)));
                w.qs[i % 16] |= static_cast<std::uint8_t>((q & 15u) << (i < 16 ? 0 : 4));
                if constexpr (five_bits) {
                    w.qh[i / 8] |= static_cast<std::uint8_t>((q >> 4) << (i % 8));
                }
            }
        }
        dst[b] = w;
    }
    return true;
}

template<class Weight>
bool unpack_weights(const Weight* src, float* dst, std::size_t count) noexcept {
    if (!src || !dst || !detail::valid_count(count)) return false;
    for (std::size_t b = 0; b < count / QK; ++b, dst += QK) {
        const float d = half_to_float(src[b].d);
        const float minimum = half_to_float(src[b].m);
        for (std::size_t i = 0; i < QK; ++i) {
            dst[i] = static_cast<float>(detail::code(src[b], i)) * d + minimum;
        }
    }
    return true;
}

}  // namespace

bool quantize_q4_1(const float* src, BlockQ4_1* dst, std::size_t count) noexcept {
    return quantize_weights(src, dst, count);
}

bool quantize_q5_1(const float* src, BlockQ5_1* dst, std::size_t count) noexcept {
    return quantize_weights(src, dst, count);
}

bool dequantize(const BlockQ4_1* src, float* dst, std::size_t count) noexcept {
    return unpack_weights(src, dst, count);
}

bool dequantize(const BlockQ5_1* src, float* dst, std::size_t count) noexcept {
    return unpack_weights(src, dst, count);
}

bool dequantize(const BlockQ8_1* src, float* dst, std::size_t count) noexcept {
    if (!src || !dst || !detail::valid_count(count)) return false;
    for (std::size_t b = 0; b < count / QK; ++b, dst += QK) {
        for (std::size_t i = 0; i < QK; ++i) dst[i] = src[b].d * src[b].qs[i];
    }
    return true;
}

}  // namespace qgemv
