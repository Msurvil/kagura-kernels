// SPDX-License-Identifier: MIT
#include "detail.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace iq4xs {
namespace {

// Finite, in-range binary32 to binary16 with round-to-nearest, ties to even.
std::uint16_t to_half(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const unsigned sign = (bits >> 16) & 0x8000u;
    const unsigned exp = (bits >> 23) & 255u;
    if (exp < 102) return static_cast<std::uint16_t>(sign);
    const unsigned fraction = bits & 0x7fffffu;
    const unsigned shift = exp < 113 ? 126 - exp : 13;
    const unsigned mantissa = exp < 113 ? fraction | 0x800000u : fraction;
    const unsigned bias = (1u << (shift - 1)) - 1 + ((mantissa >> shift) & 1);
    const unsigned e = exp < 113 ? 0 : (exp - 112) << 10;
    return static_cast<std::uint16_t>(sign | (e + ((mantissa + bias) >> shift)));
}

std::uint8_t nearest(double x) noexcept {
    unsigned first = 0, last = 15;
    while (first < last) {
        const unsigned mid = (first + last) / 2;
        if (2 * x > kvalues_iq4nl[mid] + kvalues_iq4nl[mid + 1]) first = mid + 1;
        else last = mid;
    }
    return static_cast<std::uint8_t>(first);
}

// The asymmetric codebook allows either sign. Fit both orientations and keep
// the least squared error before sharing a binary16 scale across the groups.
double fit_group(const float* x) noexcept {
    double peak = 0;
    for (int j = 0; j < 32; ++j) peak = std::max(peak, std::abs(double(x[j])));
    if (peak == 0) return 0;
    double best = 0, error = std::numeric_limits<double>::infinity();
    for (const double initial : {peak / 127, -peak / 127}) {
        double s = initial;
        for (int step = 0; step < 5 && s != 0; ++step) {
            double xy = 0, yy = 0, loss = 0;
            for (int j = 0; j < 32; ++j) {
                const int q = kvalues_iq4nl[nearest(x[j] / s)];
                xy += double(x[j]) * q;
                yy += q * q;
                const double delta = x[j] - s * q;
                loss += delta * delta;
            }
            if (loss < error) {
                best = s;
                error = loss;
            }
            const double next = xy / yy;
            if (next == s) break;
            s = next;
        }
    }
    return best;
}

} // namespace

bool pack_iq4xs(std::uint16_t d, std::span<const std::int8_t, 8> scales,
                std::span<const std::uint8_t, QK_K> indices, BlockIQ4XS& out) noexcept {
    BlockIQ4XS block{};
    block.d = d;
    for (unsigned g = 0; g < 8; ++g) {
        if (scales[g] < -32 || scales[g] > 31) return false;
        const unsigned encoded = unsigned(scales[g] + 32);
        block.scales_h |= static_cast<std::uint16_t>((encoded >> 4) << (2 * g));
        block.scales_l[g / 2] |= static_cast<std::uint8_t>((encoded & 15) << (4 * (g % 2)));
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned lo = indices[32 * g + j], hi = indices[32 * g + j + 16];
            if (lo > 15 || hi > 15) return false;
            block.qs[16 * g + j] = static_cast<std::uint8_t>(lo | (hi << 4));
        }
    }
    out = block;
    return true;
}

bool quantize_iq4xs(std::span<const float, QK_K> x, BlockIQ4XS& out) noexcept {
    for (float v : x) if (!std::isfinite(v)) return false;
    std::array<double, 8> local{};
    double strongest = 0;
    for (unsigned g = 0; g < 8; ++g) {
        local[g] = fit_group(&x[32 * g]);
        if (std::abs(local[g]) > std::abs(strongest)) strongest = local[g];
    }
    if (std::abs(strongest) > 65504.0 * 32) return false;
    auto bits = to_half(strongest == 0 ? 0.f : static_cast<float>(-strongest / 32));
    // Use fewer scale levels when the ideal shared scale would round to zero.
    if (strongest != 0 && (bits & 0x7fff) == 0) bits |= 1;
    const double d = detail::half_to_float(bits);
    std::array<std::int8_t, 8> scales{};
    std::array<std::uint8_t, QK_K> indices{};
    for (unsigned g = 0; g < 8 && d != 0; ++g) {
        scales[g] = static_cast<std::int8_t>(std::clamp(std::round(local[g] / d), -32., 31.));
        const double s = scales[g] * d;
        if (s == 0) continue;
        for (unsigned j = g * 32; j < (g + 1) * 32; ++j) indices[j] = nearest(x[j] / s);
    }
    return pack_iq4xs(bits, scales, indices, out);
}

void dequantize_iq4xs(const BlockIQ4XS& block, std::span<float, QK_K> out) noexcept {
    const float d = detail::half_to_float(block.d);
    for (unsigned g = 0; g < 8; ++g) {
        const float s = d * static_cast<float>(detail::scale(block, g));
        for (unsigned j = 0; j < 16; ++j) {
            const auto code = block.qs[16 * g + j];
            out[32 * g + j] = s * kvalues_iq4nl[code & 15];
            out[32 * g + j + 16] = s * kvalues_iq4nl[code >> 4];
        }
    }
}

bool quantize_q8_k(std::span<const float> x, std::span<BlockQ8K> out) noexcept {
    if (x.empty() || x.size() % QK_K || out.size() < x.size() / QK_K) return false;
    for (std::size_t b = 0; b < x.size() / QK_K; ++b) {
        const auto* src = &x[b * QK_K];
        auto& dst = out[b];
        float peak = 0;
        for (unsigned j = 0; j < QK_K; ++j) {
            if (!std::isfinite(src[j])) return false;
            if (std::abs(src[j]) > std::abs(peak)) peak = src[j];
        }
        if (peak == 0) {
            dst = {};
            continue;
        }
        // Map the signed extreme to -127, avoiding overflow of 1/d for tiny inputs.
        dst.d = peak / -127.f;
        const double inv = -127.0 / peak;
        for (unsigned g = 0; g < 16; ++g) {
            int sum = 0;
            for (unsigned j = 16 * g; j < 16 * (g + 1); ++j) {
                const auto q = static_cast<std::int8_t>(std::nearbyint(src[j] * inv));
                dst.qs[j] = q;
                sum += q;
            }
            dst.bsums[g] = static_cast<std::int16_t>(sum);
        }
    }
    return true;
}

} // namespace iq4xs
