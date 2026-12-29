// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>

namespace q3k {
namespace {

// Round a finite scale in the binary16 range to nearest, ties to even.
std::uint16_t to_half(float value) noexcept {
    const auto raw = std::bit_cast<std::uint32_t>(value);
    const auto sign = (raw >> 16) & 0x8000u;
    const auto bits = raw & 0x7fffffffu;
    const auto exp = bits >> 23;
    if (exp < 102) return static_cast<std::uint16_t>(sign);
    if (exp < 113) {
        const auto mant = (bits & 0x7fffffu) | 0x800000u;
        const auto shift = 126u - exp;
        const auto bias = (1u << (shift - 1)) - 1u;
        const auto rounded = (mant + bias + ((mant >> shift) & 1u)) >> shift;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const auto rounded = bits - (112u << 23) + 4095u + ((bits >> 13) & 1u);
    return static_cast<std::uint16_t>(sign | (rounded >> 13));
}

int nearest(float x, int lo, int hi) noexcept {
    x = std::clamp(x, static_cast<float>(lo), static_cast<float>(hi));
    return static_cast<int>(x + std::copysign(0.5f, x));
}

// Use the longer (-4) side of the code range for the largest magnitude,
// then fit a least-squares scale to the initial integer assignments.
float group_scale(const float* x) noexcept {
    float peak = 0;
    for (int i = 0; i < 16; ++i) {
        if (std::abs(x[i]) > std::abs(peak)) peak = x[i];
    }
    const float step = -0.25f * peak;
    if (step == 0) return 0;
    float dot = 0;
    int norm = 0;
    for (int i = 0; i < 16; ++i) {
        const int q = nearest(x[i] / step, -4, 3);
        dot += x[i] * static_cast<float>(q);
        norm += q * q;
    }
    return dot / static_cast<float>(norm);
}

bool quantize_block(const float* x, BlockQ3K& out) noexcept {
    float groups[16];
    float largest = 0;
    for (std::size_t i = 0; i < QK_K; ++i) {
        if (!(std::abs(x[i]) <= 65504.f * 32 * 4)) return false;
    }
    for (int g = 0; g < 16; ++g) {
        groups[g] = group_scale(x + 16 * g);
        if (std::abs(groups[g]) > std::abs(largest)) largest = groups[g];
    }

    const auto half = to_half(std::clamp(-largest / 32, -65504.f, 65504.f));
    const float d = detail::from_half(half);
    std::int8_t scales[16], codes[QK_K];
    for (int g = 0; g < 16; ++g) {
        const int s = d == 0 ? 0 : nearest(groups[g] / d, -32, 31);
        scales[g] = static_cast<std::int8_t>(s);
        const float step = d * static_cast<float>(s);
        for (int j = 16 * g; j < 16 * (g + 1); ++j) {
            codes[j] = static_cast<std::int8_t>(step == 0 ? 0 : nearest(x[j] / step, -4, 3));
        }
    }
    return pack_q3k(codes, scales, half, out);
}

void dequantize_block(const BlockQ3K& w, float* out) noexcept {
    const float d = detail::from_half(w.d);
    for (std::size_t g = 0; g < 16; ++g) {
        const float step = d * static_cast<float>(detail::scale(w, g));
        for (std::size_t i = 16 * g; i < 16 * (g + 1); ++i) {
            out[i] = step * static_cast<float>(detail::code(w, i));
        }
    }
}

} // namespace

bool pack_q3k(std::span<const std::int8_t, QK_K> codes,
              std::span<const std::int8_t, 16> scales,
              std::uint16_t d, BlockQ3K& out) noexcept {
    BlockQ3K w{};
    w.d = d;
    for (std::size_t g = 0; g < 16; ++g) {
        const int s = scales[g] + 32;
        if (s < 0 || s > 63) return false;
        w.scales[g % 8] |= static_cast<std::uint8_t>((s & 15) << (4 * (g / 8)));
        w.scales[8 + g % 4] |= static_cast<std::uint8_t>((s >> 4) << (2 * (g / 4)));
    }
    for (std::size_t i = 0; i < QK_K; ++i) {
        const int u = codes[i] + 4;
        if (u < 0 || u > 7) return false;
        w.hmask[i % 32] |= static_cast<std::uint8_t>((u >> 2) << (i / 32));
        w.qs[32 * (i / 128) + i % 32] |= static_cast<std::uint8_t>((u & 3) << (2 * ((i / 32) % 4)));
    }
    out = w;
    return true;
}

bool quantize_q3k(std::span<const float> x, std::span<BlockQ3K> out) noexcept {
    if (x.empty() || x.size() % QK_K || x.size() / QK_K > out.size()) return false;
    for (std::size_t i = 0; i < x.size() / QK_K; ++i) {
        if (!quantize_block(x.data() + i * QK_K, out[i])) return false;
    }
    return true;
}

bool dequantize_q3k(std::span<const BlockQ3K> x, std::span<float> out) noexcept {
    if (x.empty() || x.size() > out.size() / QK_K) return false;
    for (std::size_t i = 0; i < x.size(); ++i) {
        dequantize_block(x[i], out.data() + i * QK_K);
    }
    return true;
}

bool quantize_q8k(std::span<const float> x, std::span<BlockQ8K> out) noexcept {
    if (x.empty() || x.size() % QK_K || x.size() / QK_K > out.size()) return false;
    for (std::size_t b = 0; b < x.size() / QK_K; ++b) {
        const float* a = x.data() + b * QK_K;
        auto& q = out[b];
        float peak = 0;
        for (std::size_t i = 0; i < QK_K; ++i) {
            if (!std::isfinite(a[i])) return false;
            if (std::abs(a[i]) > std::abs(peak)) peak = a[i];
        }
        q.d = peak * (-1.f / 128);
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int i = 16 * g; i < 16 * (g + 1); ++i) {
                const int code = q.d == 0 ? 0 : nearest(a[i] / q.d, -128, 127);
                q.qs[i] = static_cast<std::int8_t>(code);
                sum += code;
            }
            q.bsums[g] = static_cast<std::int16_t>(sum);
        }
    }
    return true;
}

bool gemv_f32(MatrixView w, std::span<const float> x, std::span<float> y) noexcept {
    if (!w.valid() || x.size() < w.cols || y.size() < w.rows) return false;
    float decoded[QK_K];
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.stride_bytes;
        float sum = 0;
        for (std::size_t b = 0; b < w.cols / QK_K; ++b) {
            dequantize_block(detail::load_block(row + b * sizeof(BlockQ3K)), decoded);
            for (std::size_t i = 0; i < QK_K; ++i) sum += decoded[i] * x[b * QK_K + i];
        }
        y[r] = sum;
    }
    return true;
}

} // namespace q3k
