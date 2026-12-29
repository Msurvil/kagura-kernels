// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace iq2s {

std::uint16_t fp32_to_fp16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000);
    const unsigned frac = bits & 0x7fffff;
    const int exp = static_cast<int>((bits >> 23) & 255) - 127;
    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | (exp == 128 && frac ? 0x7e00 : 0x7c00));
    }
    if (exp < -25) return sign;

    // Shift the binary point for subnormals, then round to nearest, ties to even.
    const bool sub = exp < -14;
    const unsigned shift = sub ? static_cast<unsigned>(-exp - 1) : 13U;
    const unsigned sig = sub ? frac | 0x800000U : frac;
    const unsigned rounded = (sig + ((1U << (shift - 1)) - 1) + ((sig >> shift) & 1)) >> shift;
    const unsigned base = sub ? 0 : static_cast<unsigned>(exp + 15) << 10;
    return static_cast<std::uint16_t>(sign | (base + rounded));
}

bool pack(const IQ2SCodes& codes, BlockIQ2S& dst) noexcept {
    BlockIQ2S b{};
    b.d = codes.d;
    for (unsigned g = 0; g < 32; ++g) {
        const unsigned index = codes.indices[g];
        if (index >= iq2s_grid.size()) return false;
        b.qs[g] = static_cast<std::uint8_t>(index);
        b.qs[g + 32] = codes.signs[g];
        b.qh[g / 4] |= static_cast<std::uint8_t>((index >> 8) << (2 * (g % 4)));
    }
    for (unsigned s = 0; s < 16; ++s) {
        if (codes.scales[s] > 15) return false;
        b.scales[s / 2] |= static_cast<std::uint8_t>(codes.scales[s] << (4 * (s % 2)));
    }
    dst = b;
    return true;
}

void dequantize(const BlockIQ2S& src, std::span<float, QK_K> dst) noexcept {
    const float d = fp16_to_fp32(src.d);
    for (unsigned g = 0; g < 32; ++g) {
        const float db = d * (0.5f + static_cast<float>(detail::scale_code(src, g / 2))) * 0.25f;
        const auto grid = detail::magnitudes(src, g);
        for (unsigned j = 0; j < 8; ++j) {
            dst[8 * g + j] = db * static_cast<float>(detail::weight(grid, src.qs[32 + g], j));
        }
    }
}

namespace {

// At fixed d, minimize the squared error over every scale and both 8-tuples.
// The constant term sum(x*x) cancels in all comparisons. Return a new least
// squares estimate for the common scale with the chosen codes held fixed.
float fit_codes(const float* magnitudes, IQ2SCodes& codes) noexcept {
    const float d = fp16_to_fp32(codes.d) * 0.125f;
    float numerator = 0, denominator = 0;
    for (unsigned s = 0; s < 16; ++s) {
        float dot[2][1024]{};
        float norm[1024]{};
        for (unsigned i = 0; i < iq2s_grid.size(); ++i) {
            for (unsigned j = 0; j < 8; ++j) {
                const float v = static_cast<float>((iq2s_grid[i] >> (8 * j)) & 255);
                norm[i] += v * v;
                dot[0][i] += v * magnitudes[16 * s + j];
                dot[1][i] += v * magnitudes[16 * s + 8 + j];
            }
        }
        float best = std::numeric_limits<float>::infinity();
        for (unsigned ls = 0; ls < 16; ++ls) {
            const float a = d * static_cast<float>(2 * ls + 1);
            unsigned chosen[2]{};
            float error = 0;
            for (unsigned k = 0; k < 2; ++k) {
                float cost = std::numeric_limits<float>::infinity();
                for (unsigned i = 0; i < iq2s_grid.size(); ++i) {
                    const float candidate = a * norm[i] - 2 * dot[k][i];
                    if (candidate < cost) {
                        cost = candidate;
                        chosen[k] = i;
                    }
                }
                error += a * cost;
            }
            if (error < best) {
                best = error;
                codes.scales[s] = static_cast<std::uint8_t>(ls);
                codes.indices[2 * s] = static_cast<std::uint16_t>(chosen[0]);
                codes.indices[2 * s + 1] = static_cast<std::uint16_t>(chosen[1]);
            }
        }
        const float a = 0.125f * static_cast<float>(2 * codes.scales[s] + 1);
        for (unsigned k = 0; k < 2; ++k) {
            const auto i = codes.indices[2 * s + k];
            numerator += a * dot[k][i];
            denominator += a * a * norm[i];
        }
    }
    return numerator / denominator;
}

} // namespace

bool quantize_iq2s(std::span<const float, QK_K> src, BlockIQ2S& dst) noexcept {
    IQ2SCodes codes{};
    float mag[QK_K];
    float peak = 0;
    for (unsigned j = 0; j < QK_K; ++j) {
        if (!std::isfinite(src[j])) return false;
        mag[j] = std::abs(src[j]);
        peak = std::max(peak, mag[j]);
        if (src[j] < 0) codes.signs[j / 8] |= static_cast<std::uint8_t>(1U << (j % 8));
    }
    constexpr float max_code = 43 * 31 * 0.125f;
    if (peak > 65504 * max_code) return false;
    if (peak <= 0x1p-25f) {
        dst = {};
        return true;
    }
    codes.d = std::max<std::uint16_t>(1, fp32_to_fp16(peak / max_code));
    for (unsigned iter = 0; iter < 3; ++iter) {
        const float next = fit_codes(mag, codes);
        const auto rounded = fp32_to_fp16(std::min(next, 65504.0f));
        if (iter == 2 || rounded == codes.d) break;
        codes.d = rounded;
    }
    return pack(codes, dst);
}

bool quantize_q8_k(std::span<const float> src, std::span<BlockQ8K> dst) noexcept {
    if (src.empty() || src.size() % QK_K || src.size() / QK_K > dst.size()) return false;
    for (std::size_t b = 0; b < src.size() / QK_K; ++b) {
        const float* x = src.data() + b * QK_K;
        float peak = 0;
        for (unsigned j = 0; j < QK_K; ++j) {
            if (!std::isfinite(x[j])) return false;
            peak = std::max(peak, std::abs(x[j]));
        }
        auto& block = dst[b];
        if (peak == 0) {
            block = {};
            continue;
        }
        block.d = std::max(peak / 127, std::numeric_limits<float>::denorm_min());
        const float inv = 1 / block.d;
        for (unsigned s = 0; s < 16; ++s) {
            int sum = 0;
            for (unsigned j = 16 * s; j < 16 * s + 16; ++j) {
                const float v = std::isfinite(inv) ? x[j] * inv : x[j] / block.d;
                const int q = std::clamp(static_cast<int>(v + std::copysign(0.5f, v)), -127, 127);
                block.qs[j] = static_cast<std::int8_t>(q);
                sum += q;
            }
            block.bsums[s] = static_cast<std::int16_t>(sum);
        }
    }
    return true;
}

} // namespace iq2s
