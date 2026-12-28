// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include "tables.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace iq2xxs {
namespace {

// Positive finite binary16 scale, rounded to nearest with ties to even.
std::uint16_t encode_scale(float d) noexcept {
    if (d < 0x1p-14f) {
        const float scaled = d * 0x1p24f;
        const auto whole = static_cast<unsigned>(scaled);
        const float remainder = scaled - static_cast<float>(whole);
        return static_cast<std::uint16_t>(whole + (remainder > 0.5f ||
                                                 (remainder == 0.5f && (whole & 1u))));
    }
    const auto bits = std::bit_cast<std::uint32_t>(d);
    const auto rounded = bits + 0xfffu + ((bits >> 13) & 1u);
    return static_cast<std::uint16_t>((rounded >> 13) - (112u << 10));
}

struct Fit {
    double dot = 0, norm = 0;
    std::uint32_t indices = 0, signs = 0;
};

// For fixed scale, independently minimize squared error in each octet. If
// the preferred signs have odd parity, reverse the least expensive lane.
Fit fit_group(const float* x, double scale) noexcept {
    Fit result;
    for (unsigned g = 0; g < 4; ++g, x += 8) {
        unsigned signs = 0;
        for (unsigned j = 0; j < 8; ++j) {
            signs |= static_cast<unsigned>(x[j] < 0) << j;
        }
        const bool odd = (std::popcount(signs) & 1) != 0;
        double best = std::numeric_limits<double>::infinity();
        double best_dot = 0, best_norm = 0;
        unsigned index = 0, mask = 0;
        for (unsigned i = 0; i < detail::grid.size(); ++i) {
            double dot = 0, norm = 0, least = std::numeric_limits<double>::infinity();
            unsigned flip = 0;
            auto magnitudes = detail::grid[i];
            for (unsigned j = 0; j < 8; ++j, magnitudes >>= 8) {
                const double w = static_cast<double>(magnitudes & 255u);
                const double product = w * std::abs(x[j]);
                dot += product;
                norm += w * w;
                if (product < least) {
                    least = product;
                    flip = 1u << j;
                }
            }
            if (odd) dot -= 2 * least;
            const double score = scale * norm - 2 * dot;
            if (score < best) {
                best = score;
                best_dot = dot;
                best_norm = norm;
                index = i;
                mask = signs ^ (odd ? flip : 0);
            }
        }
        result.dot += best_dot;
        result.norm += best_norm;
        result.indices |= index << (8 * g);
        result.signs |= (mask & 127u) << (7 * g);
    }
    return result;
}

} // namespace

bool quantize_block(std::span<const float, QK> x, BlockIQ2XXS& out) noexcept {
    // Alternate nearest-codeword selection and least-squares scale fitting.
    double scales[8]{};
    for (unsigned s = 0; s < 8; ++s) {
        const float* group = x.data() + 32 * s;
        double energy = 0;
        for (unsigned j = 0; j < 32; ++j) {
            if (!std::isfinite(group[j])) return false;
            energy += static_cast<double>(group[j]) * group[j];
        }
        if (energy == 0) continue;
        double scale = std::sqrt(energy / 32) / 16;
        for (unsigned i = 0; i < 5; ++i) {
            const Fit fit = fit_group(group, scale);
            const double next = fit.dot / fit.norm;
            if (next == scale) break;
            scale = next;
        }
        scales[s] = scale;
    }

    const double target = *std::max_element(scales, scales + 8) / 3.875;
    if (target > 65504) return false;
    out = {};
    out.d = encode_scale(static_cast<float>(target));
    if (!out.d) return true;

    const double d = detail::half_to_float(out.d);
    for (unsigned s = 0; s < 8; ++s) {
        const auto ls = std::min(15u, static_cast<unsigned>(4 * scales[s] / d));
        const Fit fit = fit_group(x.data() + 32 * s, d * (0.5 + ls) * 0.25);
        const std::uint32_t control = fit.signs | (ls << 28);
        std::memcpy(out.qs + 4 * s, &fit.indices, 4);
        std::memcpy(out.qs + 4 * s + 2, &control, 4);
    }
    return true;
}

void dequantize(const BlockIQ2XXS& block, std::span<float, QK> out) noexcept {
    const float d = detail::half_to_float(block.d);
    for (unsigned s = 0; s < 8; ++s) {
        const auto indices = detail::word(block.qs + 4 * s);
        const auto control = detail::word(block.qs + 4 * s + 2);
        const float db = detail::subscale(d, control);
        for (unsigned g = 0; g < 4; ++g) {
            auto magnitudes = detail::grid[(indices >> (8 * g)) & 255];
            const auto signs = detail::ksigns[(control >> (7 * g)) & 127];
            for (unsigned j = 0; j < 8; ++j, magnitudes >>= 8) {
                const auto value = static_cast<float>(magnitudes & 255);
                out[32 * s + 8 * g + j] = db * ((signs >> j) & 1 ? -value : value);
            }
        }
    }
}

} // namespace iq2xxs
