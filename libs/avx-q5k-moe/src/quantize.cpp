// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace q5k {

float fp16_to_float(std::uint16_t bits) noexcept {
    return detail::half(bits);
}

std::uint16_t float_to_fp16(float x) noexcept {
    static_assert(std::numeric_limits<float>::is_iec559);
    const auto bits = std::bit_cast<std::uint32_t>(x);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto mag = bits & 0x7fffffffu;
    const auto exp = mag >> 23;
    if (exp >= 143)
        return static_cast<std::uint16_t>(sign | (mag > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (exp < 102)
        return static_cast<std::uint16_t>(sign);

    // Round to nearest, breaking ties toward the even low bit.
    const bool subnormal = exp < 113;
    const auto mant = subnormal ? (mag & 0x7fffffu) | 0x800000u : mag - 0x38000000u;
    const auto shift = subnormal ? 126u - exp : 13u;
    const auto bias = (1u << (shift - 1)) - 1u + ((mant >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | ((mant + bias) >> shift));
}

bool pack_q5k(const Q5KCodes& c, BlockQ5K& dst) noexcept {
    BlockQ5K w{};
    w.d = c.d;
    w.dmin = c.dmin;
    for (int i = 0; i < 4; ++i) {
        if ((c.scales[i] | c.scales[i + 4] | c.mins[i] | c.mins[i + 4]) > 63)
            return false;
        w.scales[i] = static_cast<std::uint8_t>(c.scales[i] | ((c.scales[i + 4] >> 4) << 6));
        w.scales[i + 4] = static_cast<std::uint8_t>(c.mins[i] | ((c.mins[i + 4] >> 4) << 6));
        w.scales[i + 8] = static_cast<std::uint8_t>((c.scales[i + 4] & 15) |
                                                   ((c.mins[i + 4] & 15) << 4));
    }
    for (int g = 0; g < 8; ++g) {
        for (int j = 0; j < 32; ++j) {
            const int q = c.values[g * 32 + j];
            if (q > 31) return false;
            w.qh[j] |= static_cast<std::uint8_t>((q >> 4) << g);
            w.qs[g / 2 * 32 + j] |= static_cast<std::uint8_t>((q & 15) << (4 * (g % 2)));
        }
    }
    dst = w;
    return true;
}

namespace {

std::uint8_t nearest(float x, float limit) noexcept {
    return static_cast<std::uint8_t>(std::clamp(x, 0.0f, limit) + 0.5f);
}

std::uint16_t global_scale(float largest) noexcept {
    if (largest == 0) return 0;
    return std::max<std::uint16_t>(1, float_to_fp16(largest / 63.0f));
}

bool encode_block(const float* x, BlockQ5K& dst) noexcept {
    Q5KCodes c{};
    float steps[8], mins[8];
    float max_step = 0, max_min = 0;
    for (int g = 0; g < 8; ++g) {
        float lo = 0, hi = 0;
        for (int j = 0; j < 32; ++j) {
            const float v = x[32 * g + j];
            if (!std::isfinite(v)) return false;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        steps[g] = (hi - lo) / 31.0f;
        mins[g] = -lo;
        max_step = std::max(max_step, steps[g]);
        max_min = std::max(max_min, mins[g]);
    }
    c.d = global_scale(max_step);
    c.dmin = global_scale(max_min);
    const float d = detail::half(c.d);
    const float dm = detail::half(c.dmin);
    if (!std::isfinite(d) || !std::isfinite(dm)) return false;

    // Fit the value codes against the actual stored (rounded) factors.
    for (int g = 0; g < 8; ++g) {
        c.scales[g] = d != 0 ? nearest(steps[g] / d, 63) : 0;
        c.mins[g] = dm != 0 ? nearest(mins[g] / dm, 63) : 0;
        const float scale = d * c.scales[g];
        const float offset = dm * c.mins[g];
        if (scale == 0) continue;
        for (int j = 32 * g; j < 32 * (g + 1); ++j)
            c.values[j] = nearest((x[j] + offset) / scale, 31);
    }
    return pack_q5k(c, dst);
}

bool encode_activation(const float* x, BlockQ8K& dst) noexcept {
    float extreme = 0;
    for (std::size_t i = 0; i < QK_K; ++i) {
        if (!std::isfinite(x[i])) return false;
        if (std::abs(x[i]) > std::abs(extreme)) extreme = x[i];
    }
    dst.d = extreme / -128.0f;
    if (dst.d == 0) {
        dst = {};
        return true;
    }
    // Division keeps the conversion bounded even for subnormal scales.
    const bool tiny = std::abs(dst.d) < std::numeric_limits<float>::min();
    const float inverse = tiny ? 0.0f : 1.0f / dst.d;
    for (int g = 0; g < 16; ++g) {
        int sum = 0;
        for (int j = 16 * g; j < 16 * (g + 1); ++j) {
            const float v = tiny ? x[j] / dst.d : x[j] * inverse;
            const int q = std::clamp(static_cast<int>(v + std::copysign(0.5f, v)), -128, 127);
            dst.qs[j] = static_cast<std::int8_t>(q);
            sum += q;
        }
        dst.bsums[g] = static_cast<std::int16_t>(sum);
    }
    return true;
}

}  // namespace

bool quantize_q5k(std::span<const float> src, std::span<BlockQ5K> dst) noexcept {
    if (src.size() % QK_K || dst.size() < src.size() / QK_K) return false;
    for (std::size_t i = 0; i < src.size() / QK_K; ++i)
        if (!encode_block(src.data() + i * QK_K, dst[i])) return false;
    return true;
}

bool quantize_q8k(std::span<const float> src, std::span<BlockQ8K> dst) noexcept {
    if (src.size() % QK_K || dst.size() < src.size() / QK_K) return false;
    for (std::size_t i = 0; i < src.size() / QK_K; ++i)
        if (!encode_activation(src.data() + i * QK_K, dst[i])) return false;
    return true;
}

void detail::dequant_block(const BlockQ5K& w, float* dst) noexcept {
    const auto f = factors(reinterpret_cast<const std::byte*>(&w));
    for (int g = 0; g < 8; ++g) {
        const float scale = half(w.d) * f.scales[g];
        const float offset = half(w.dmin) * f.mins[g];
        for (int j = 0; j < 32; ++j)
            dst[32 * g + j] = scale * static_cast<float>(code(w, g, j)) - offset;
    }
}

bool dequantize_q5k(std::span<const BlockQ5K> src, std::span<float> dst) noexcept {
    if (dst.size() / QK_K < src.size()) return false;
    for (std::size_t i = 0; i < src.size(); ++i)
        detail::dequant_block(src[i], dst.data() + i * QK_K);
    return true;
}

}  // namespace q5k
