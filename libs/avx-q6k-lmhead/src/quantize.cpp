// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <cmath>

namespace q6k {
namespace {

// Finite magnitudes up to 65504. Round to nearest, ties to even.
std::uint16_t to_half(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto exponent = (bits >> 23) & 255u;
    if (exponent < 102) return static_cast<std::uint16_t>(sign);

    const auto shift = exponent < 113 ? 126u - exponent : 13u;
    const auto mantissa = (bits & 0x7fffffu) | 0x800000u;
    const auto base = exponent < 113 ? 0u : (exponent - 113u) << 10;
    const auto bias = (1u << (shift - 1)) - 1 + ((mantissa >> shift) & 1);
    return static_cast<std::uint16_t>(sign | (base + ((mantissa + bias) >> shift)));
}

bool signed_peak(const float* x, std::size_t n, float& peak) noexcept {
    peak = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return false;
        if (std::abs(x[i]) > std::abs(peak)) peak = x[i];
    }
    return true;
}

std::int8_t encode(float value, float step, int range) noexcept {
    if (step == 0) return 0;
    const float scaled = std::clamp(value / step, static_cast<float>(-range),
                                     static_cast<float>(range - 1));
    return static_cast<std::int8_t>(std::round(scaled));
}

bool quantize_block(const float* x, BlockQ6K& block) noexcept {
    float steps[16];
    float peak_step = 0;
    for (std::size_t g = 0; g < 16; ++g) {
        const float* group = x + g * 16;
        float peak;
        if (!signed_peak(group, 16, peak)) return false;
        // Use the extra negative code for the largest magnitude, then
        // fit the scale by least squares with those integer codes fixed.
        const float initial = peak / -32;
        double cross = 0;
        int norm = 0;
        for (std::size_t i = 0; i < 16; ++i) {
            const int q = encode(group[i], initial, 32);
            cross += static_cast<double>(group[i]) * q;
            norm += q * q;
        }
        steps[g] = norm ? static_cast<float>(cross / norm) : 0;
        if (std::abs(steps[g]) > std::abs(peak_step)) peak_step = steps[g];
    }
    const float scale = peak_step / -128;
    if (std::abs(scale) > 65504) return false;
    const auto bits = to_half(scale);
    const float d = detail::from_half(bits);
    std::int8_t scales[16], codes[QK_K];
    for (std::size_t g = 0; g < 16; ++g) {
        scales[g] = encode(steps[g], d, 128);
        const float rounded_step = d * scales[g];
        for (std::size_t i = 16 * g; i < 16 * (g + 1); ++i) {
            codes[i] = encode(x[i], rounded_step, 32);
        }
    }
    return pack_q6k(codes, scales, bits, block);
}

}  // namespace

bool pack_q6k(std::span<const std::int8_t> codes, std::span<const std::int8_t> scales,
              std::uint16_t d, BlockQ6K& out) noexcept {
    if (codes.size() != QK_K || scales.size() != 16 || (d & 0x7c00) == 0x7c00) {
        return false;
    }
    BlockQ6K packed{};
    for (std::size_t i = 0; i < QK_K; ++i) {
        if (codes[i] < -32 || codes[i] > 31) return false;
        const int u = codes[i] + 32;
        const auto plane = (i / 32) % 4;
        packed.ql[64 * (i / 128) + i % 64] |=
            static_cast<std::uint8_t>((u & 15) << (4 * (plane / 2)));
        packed.qh[32 * (i / 128) + i % 32] |=
            static_cast<std::uint8_t>((u >> 4) << (2 * plane));
    }
    std::copy(scales.begin(), scales.end(), packed.scales);
    packed.d = d;
    out = packed;
    return true;
}

bool quantize_q6k(std::span<const float> input, std::span<BlockQ6K> out) noexcept {
    if (input.empty() || input.size() % QK_K || input.size() / QK_K > out.size()) {
        return false;
    }
    for (std::size_t b = 0; b < input.size() / QK_K; ++b) {
        if (!quantize_block(input.data() + b * QK_K, out[b])) return false;
    }
    return true;
}

bool dequantize_q6k(std::span<const BlockQ6K> input, std::span<float> out) noexcept {
    if (input.empty() || input.size() > out.size() / QK_K) return false;
    for (const auto& block : input) {
        const float d = detail::from_half(block.d);
        for (std::size_t i = 0; i < QK_K; ++i) {
            const auto code = static_cast<float>(detail::unpack(block, i));
            out[i] = d * block.scales[i / 16] * code;
        }
        out = out.subspan(QK_K);
    }
    return true;
}

bool quantize_q8k(std::span<const float> input, std::span<BlockQ8K> out) noexcept {
    if (input.empty() || input.size() % QK_K || input.size() / QK_K > out.size()) {
        return false;
    }
    for (std::size_t b = 0; b < input.size() / QK_K; ++b) {
        auto& block = out[b];
        const float* x = input.data() + b * QK_K;
        float peak;
        if (!signed_peak(x, QK_K, peak)) return false;
        block.d = peak / -128;
        for (std::size_t g = 0; g < 16; ++g) {
            int sum = 0;
            for (std::size_t i = g * 16; i < (g + 1) * 16; ++i) {
                block.qs[i] = encode(x[i], block.d, 128);
                sum += block.qs[i];
            }
            block.bsums[g] = static_cast<std::int16_t>(sum);
        }
    }
    return true;
}

}  // namespace q6k
