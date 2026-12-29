// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace avxq::detail {

// Round to nearest, ties to even, including the transition into subnormals.
std::uint16_t to_half(float f) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(f);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto exponent = (bits >> 23) & 255u;
    const auto fraction = bits & 0x7fffffu;
    if (exponent >= 143) {
        const bool nan = exponent == 255 && fraction != 0;
        return static_cast<std::uint16_t>(sign | (nan ? 0x7e00u : 0x7c00u));
    }
    if (exponent < 102) return static_cast<std::uint16_t>(sign);

    const bool subnormal = exponent < 113;
    const auto shift = subnormal ? 126u - exponent : 13u;
    const auto mantissa = subnormal ? fraction | 0x800000u : fraction;
    const auto bias = (1u << (shift - 1)) - 1u + ((mantissa >> shift) & 1u);
    const auto base = subnormal ? 0u : (exponent - 112u) << 10;
    return static_cast<std::uint16_t>(sign | (base + ((mantissa + bias) >> shift)));
}

float from_half(std::uint16_t h) noexcept {
    const auto sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
    const auto exponent = (h >> 10) & 31u;
    const auto fraction = h & 1023u;
    if (exponent == 0) {
        const float value = static_cast<float>(fraction) * 0x1p-24f;
        return sign ? -value : value;
    }
    const auto e = exponent == 31 ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (e << 23) | (fraction << 13));
}

template<class W>
static W pack_weights(const float* x) noexcept {
    constexpr bool five = std::is_same_v<W, BlockQ5_0>;
    constexpr int bias = five ? 16 : 8;
    float peak = 0;
    for (size_t i = 0; i < QK; ++i) {
        if (std::abs(x[i]) > std::abs(peak)) peak = x[i];
    }
    W w{};
    const float d = peak == 0 ? 0 : peak / -bias;
    w.d = to_half(d);
    const float inv = (w.d & 0x7fff) ? 1.0f / d : 0;
    for (size_t i = 0; i < QK; ++i) {
        const int q = std::clamp(static_cast<int>(x[i] * inv + (bias + 0.5f)), 0, 2 * bias - 1);
        w.qs[i % 16] |= static_cast<std::uint8_t>((q & 15) << (4 * (i / 16)));
        if constexpr (five) {
            w.qh[i / 8] |= static_cast<std::uint8_t>((q >> 4) << (i % 8));
        }
    }
    return w;
}

BlockQ4_0 pack4(const float* x) noexcept { return pack_weights<BlockQ4_0>(x); }
BlockQ5_0 pack5(const float* x) noexcept { return pack_weights<BlockQ5_0>(x); }

void pack8(const float* x, BlockQ8_0* dst, size_t count) noexcept {
    for (size_t b = 0; b < count; ++b, x += QK) {
        float peak = 0;
        for (size_t i = 0; i < QK; ++i) peak = std::max(peak, std::abs(x[i]));
        const float d = peak / 127.0f;
        dst[b].d = to_half(d);
        const float inv = dst[b].d ? 1.0f / d : 0;
        for (size_t i = 0; i < QK; ++i) {
            const float value = x[i] * inv;
            dst[b].qs[i] = static_cast<std::int8_t>(value + std::copysign(0.5f, value));
        }
    }
}

template<class W>
static int weight(const W& w, size_t i) noexcept {
    const int lo = (w.qs[i % 16] >> (4 * (i / 16))) & 15;
    if constexpr (std::is_same_v<W, BlockQ5_0>) {
        return lo + 16 * ((w.qh[i / 8] >> (i % 8)) & 1) - 16;
    }
    return lo - 8;
}

template<class W>
static void unpack(const W& w, std::span<float, QK> out) noexcept {
    const float d = from_half(w.d);
    for (size_t i = 0; i < QK; ++i) out[i] = d * static_cast<float>(weight(w, i));
}

// Match the four-byte dot groups and final reduction order of both SIMD paths.
template<class W>
static void multiply(Problem<W> p) noexcept {
    for (size_t m = 0; m < p.batch; ++m) {
        for (size_t r = 0; r < p.rows; ++r) {
            float sums[8]{};
            for (size_t b = 0; b < p.blocks_per_row; ++b) {
                const W& w = p.w[r * p.blocks_per_row + b];
                const auto& x = p.x[m * p.blocks_per_row + b];
                const float scale = from_half(w.d) * from_half(x.d);
                for (size_t lane = 0; lane < 8; ++lane) {
                    int dot = 0;
                    for (size_t j = lane * 4; j < lane * 4 + 4; ++j) {
                        dot += weight(w, j) * x.qs[j];
                    }
                    sums[lane] += scale * static_cast<float>(dot);
                }
            }
            const float even = (sums[0] + sums[4]) + (sums[2] + sums[6]);
            const float odd = (sums[1] + sums[5]) + (sums[3] + sums[7]);
            p.y[m * p.rows + r] = even + odd;
        }
    }
}

void scalar(Problem<BlockQ4_0> p) noexcept { multiply(p); }
void scalar(Problem<BlockQ5_0> p) noexcept { multiply(p); }

} // namespace avxq::detail

namespace avxq {

void dequantize(const BlockQ4_0& w, std::span<float, QK> out) noexcept {
    detail::unpack(w, out);
}
void dequantize(const BlockQ5_0& w, std::span<float, QK> out) noexcept {
    detail::unpack(w, out);
}
void dequantize(const BlockQ8_0& x, std::span<float, QK> out) noexcept {
    const float d = detail::from_half(x.d);
    for (std::size_t i = 0; i < QK; ++i) out[i] = d * x.qs[i];
}

} // namespace avxq
