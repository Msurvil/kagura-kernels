// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include <iq1s/grid.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace iq1s {
namespace {

// Round finite, in-range magnitudes to nearest binary16, ties to even.
std::uint16_t to_half(float value) noexcept {
    const unsigned bits = std::bit_cast<unsigned>(value);
    const unsigned sign = (bits >> 16) & 0x8000u;
    const unsigned exp = (bits >> 23) & 255u;
    if (exp < 102) return static_cast<std::uint16_t>(sign);
    const unsigned shift = exp < 113 ? 126 - exp : 13;
    const unsigned mant = (bits & 0x7fffffu) | (exp < 113 ? 0x800000u : 0u);
    const unsigned bias = (1u << (shift - 1)) - 1 + ((mant >> shift) & 1);
    const unsigned base = exp < 113 ? 0 : ((exp - 112) << 10);
    return static_cast<std::uint16_t>(sign | (base + ((mant + bias) >> shift)));
}

// Estimate a local ternary amplitude by alternating assignment and centroid updates.
float amplitude(const float* x) noexcept {
    float peak = 0;
    for (unsigned j = 0; j < 32; ++j) peak = std::max(peak, std::abs(x[j]));
    for (int it = 0; it < 4; ++it) {
        float total = 0;
        int count = 0;
        for (unsigned j = 0; j < 32; ++j) {
            if (std::abs(x[j]) > 0.5f * peak) {
                total += std::abs(x[j]);
                ++count;
            }
        }
        if (count) peak = total / float(count);
    }
    return peak;
}

float nearest(const float* x, float scale, float delta, std::uint16_t& index) noexcept {
    float best = std::numeric_limits<float>::infinity();
    for (unsigned i = 0; i < iq1s_grid.size(); ++i) {
        float error = 0;
        for (unsigned k = 0; k < 8; ++k) {
            const float diff = x[k] - scale * (float(iq1s_grid[i][k]) + delta);
            error += diff * diff;
        }
        if (error < best) {
            best = error;
            index = static_cast<std::uint16_t>(i);
        }
    }
    return best;
}

} // namespace

bool pack_iq1s(float d, const std::array<Subblock, 8>& parts, BlockIQ1S& result) noexcept {
    if (!(std::abs(d) <= 65504.0f)) return false;
    BlockIQ1S block{};
    block.d = to_half(d);
    for (unsigned sb = 0; sb < 8; ++sb) {
        const auto& part = parts[sb];
        if (part.scale > 7) return false;
        unsigned tag = (unsigned(part.scale) << 12) | (part.negative_delta ? 0x8000u : 0u);
        for (unsigned g = 0; g < 4; ++g) {
            const unsigned index = part.indices[g];
            if (index >= iq1s_grid.size()) return false;
            block.qs[4 * sb + g] = static_cast<std::uint8_t>(index);
            tag |= (index >> 8) << (3 * g);
        }
        block.qh[sb] = static_cast<std::uint16_t>(tag);
    }
    result = block;
    return true;
}

bool quantize_iq1s(std::span<const float, QK_K> weights, BlockIQ1S& result) noexcept {
    for (float w : weights) {
        if (!(std::abs(w) <= 65504.0f * 15 * 1.125f)) return false;
    }
    float local[8];
    float peak = 0;
    for (unsigned sb = 0; sb < 8; ++sb) {
        local[sb] = amplitude(weights.data() + 32 * sb);
        peak = std::max(peak, local[sb]);
    }
    if (peak == 0) {
        result = {};
        return true;
    }
    const float d = std::clamp(peak / 15.0f, 0x1p-24f, 65504.0f);
    std::array<Subblock, 8> parts{};
    double numerator = 0, denominator = 0;
    for (unsigned sb = 0; sb < 8; ++sb) {
        const float* x = weights.data() + 32 * sb;
        auto& part = parts[sb];
        part.scale = static_cast<std::uint8_t>(std::min(7, int(local[sb] / (2 * d))));
        const float odd = float(2 * part.scale + 1);
        float best = std::numeric_limits<float>::infinity();
        for (float delta : {0.125f, -0.125f}) {
            std::array<std::uint16_t, 4> indices{};
            float error = 0;
            for (unsigned g = 0; g < 4; ++g) {
                error += nearest(x + 8 * g, d * odd, delta, indices[g]);
            }
            if (error < best) {
                best = error;
                part.negative_delta = delta < 0;
                part.indices = indices;
            }
        }
        // Least-squares refit of the common amplitude for the chosen codes.
        const float delta = part.negative_delta ? -0.125f : 0.125f;
        for (unsigned j = 0; j < 32; ++j) {
            const float q = odd * (float(iq1s_grid[part.indices[j / 8]][j % 8]) + delta);
            numerator += double(q) * x[j];
            denominator += double(q) * q;
        }
    }
    return pack_iq1s(std::clamp(float(numerator / denominator), 0.0f, 65504.0f), parts, result);
}

void dequantize(const BlockIQ1S& block, std::span<float, QK_K> result) noexcept {
    const float d = detail::from_half(block.d);
    for (unsigned sb = 0; sb < 8; ++sb) {
        const unsigned tag = block.qh[sb];
        const float scale = d * float(1 + 2 * ((tag >> 12) & 7));
        const float delta = (tag & 0x8000) ? -0.125f : 0.125f;
        for (unsigned g = 0; g < 4; ++g) {
            const unsigned index = block.qs[4 * sb + g] | (((tag >> (g * 3)) & 7) << 8);
            for (unsigned k = 0; k < 8; ++k) {
                result[sb * 32 + g * 8 + k] = scale * (float(iq1s_grid[index][k]) + delta);
            }
        }
    }
}

void quantize_q8_k(std::span<const float, QK_K> x, BlockQ8K& result) noexcept {
    float peak = 0;
    for (float value : x) {
        if (!std::isfinite(value)) {
            result = {};
            return;
        }
        peak = std::max(peak, std::abs(value));
    }
    result.d = peak / 127.0f;
    if (result.d == 0) {
        result = {};
        return;
    }
    const float inverse = 1.0f / result.d;
    for (unsigned group = 0; group < 16; ++group) {
        int sum = 0;
        for (unsigned k = 16 * group; k < 16 * group + 16; ++k) {
            const float scaled = std::isfinite(inverse) ? x[k] * inverse : x[k] / result.d;
            const float q = std::clamp(std::round(scaled), -127.0f, 127.0f);
            result.qs[k] = static_cast<std::int8_t>(q);
            sum += result.qs[k];
        }
        result.bsums[group] = static_cast<std::int16_t>(sum);
    }
}

} // namespace iq1s
