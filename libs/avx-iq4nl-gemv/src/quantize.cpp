// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace iq4nl {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

std::uint16_t float_to_fp16(float value) noexcept {
    const auto raw = std::bit_cast<std::uint32_t>(value);
    const auto sign = (raw >> 16) & 0x8000u;
    const auto mag = raw & 0x7fffffffu;
    const auto exp = mag >> 23;
    if (mag > 0x7f800000u) {
        return static_cast<std::uint16_t>(sign | 0x7e00u); // quiet NaN
    }
    if (exp >= 143) {
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    if (exp < 102) {
        return static_cast<std::uint16_t>(sign);
    }

    // Keep 10 fraction bits, shifting further for subnormals. Bias ties to even.
    const unsigned shift = exp < 113 ? 126 - exp : 13;
    const unsigned sig = exp < 113 ? (mag & 0x7fffffu) | 0x800000u : mag - (112u << 23);
    const unsigned bias = (1u << (shift - 1)) - 1 + ((sig >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | ((sig + bias) >> shift));
}

float fp16_to_float(std::uint16_t bits) noexcept {
    return detail::scale(bits);
}

namespace {

constexpr float max_half = 65504.0f;

// Search the 15 midpoints. An exact tie selects the lower LUT index.
unsigned nearest(float value) noexcept {
    unsigned i = 0;
    for (unsigned step = 8; step != 0; step >>= 1) {
        const unsigned j = i + step;
        const float mid = 0.5f * (kvalues_iq4nl[j - 1] + kvalues_iq4nl[j]);
        if (value > mid) {
            i = j;
        }
    }
    return i;
}

BlockIQ4NL encode_iq4nl(const float* src, float peak) noexcept {
    BlockIQ4NL best{};
    double best_error = 0; // SSE relative to the all-zero block
    if (peak == 0) {
        return best;
    }

    // Try both polarities of the asymmetric codebook and two initial ranges.
    // Fit d by least squares, then reassign indices using the stored half scale.
    for (float range : {-127.0f, 127.0f, -105.0f, 105.0f}) {
        const float initial = peak / range;
        if (initial == 0) {
            continue;
        }
        double xy = 0;
        int yy = 0;
        for (std::size_t i = 0; i < QK; ++i) {
            const int q = kvalues_iq4nl[nearest(src[i] / initial)];
            xy += static_cast<double>(src[i]) * q;
            yy += q * q;
        }
        BlockIQ4NL candidate{};
        candidate.d = float_to_fp16(static_cast<float>(std::clamp(xy / yy, -65504.0, 65504.0)));
        const float d = detail::scale(candidate.d);
        if (d == 0) {
            continue;
        }
        double error = 0;
        for (std::size_t i = 0; i < QK; ++i) {
            const unsigned index = nearest(src[i] / d);
            // Omit the common sum of squares, even for inputs far beyond FP16 range.
            const double prediction = d * kvalues_iq4nl[index];
            error += prediction * (prediction - 2.0 * src[i]);
            candidate.qs[i % 16] |= static_cast<std::uint8_t>(index << (i < 16 ? 0 : 4));
        }
        if (error < best_error) {
            best = candidate;
            best_error = error;
        }
    }
    return best;
}

BlockQ8_0 encode_q8_0(const float* src, float peak) noexcept {
    BlockQ8_0 block{};
    block.d = float_to_fp16(std::min(peak / 127.0f, max_half));
    const float d = detail::scale(block.d);
    if (d != 0) {
        for (std::size_t i = 0; i < QK; ++i) {
            const float q = std::clamp(src[i] / d, -127.0f, 127.0f);
            block.qs[i] = static_cast<std::int8_t>(std::round(q));
        }
    }
    return block;
}

template<class Block, class Encode>
bool quantize(std::span<const float> src, std::span<Block> dst, Encode encode) noexcept {
    if (src.size() % QK != 0 || src.size() / QK > dst.size()) {
        return false;
    }
    for (std::size_t b = 0; b < src.size() / QK; ++b) {
        const float* values = src.data() + b * QK;
        float peak = 0;
        for (std::size_t i = 0; i < QK; ++i) {
            if (!std::isfinite(values[i])) {
                return false;
            }
            peak = std::max(peak, std::abs(values[i]));
        }
        dst[b] = encode(values, peak);
    }
    return true;
}

} // namespace

bool quantize_iq4nl(std::span<const float> src, std::span<BlockIQ4NL> dst) noexcept {
    return quantize(src, dst, encode_iq4nl);
}

bool quantize_q8_0(std::span<const float> src, std::span<BlockQ8_0> dst) noexcept {
    return quantize(src, dst, encode_q8_0);
}

bool dequantize_iq4nl(std::span<const BlockIQ4NL> src, std::span<float> dst) noexcept {
    if (src.size() > dst.size() / QK) {
        return false;
    }
    for (const auto& block : src) {
        const float d = detail::scale(block.d);
        for (std::size_t i = 0; i < 16; ++i) {
            dst[i] = d * kvalues_iq4nl[block.qs[i] & 15];
            dst[i + 16] = d * kvalues_iq4nl[block.qs[i] >> 4];
        }
        dst = dst.subspan(QK);
    }
    return true;
}

bool dequantize_q8_0(std::span<const BlockQ8_0> src, std::span<float> dst) noexcept {
    if (src.size() > dst.size() / QK) {
        return false;
    }
    for (const auto& block : src) {
        const float d = detail::scale(block.d);
        for (std::size_t i = 0; i < QK; ++i) {
            dst[i] = d * block.qs[i];
        }
        dst = dst.subspan(QK);
    }
    return true;
}

} // namespace iq4nl
