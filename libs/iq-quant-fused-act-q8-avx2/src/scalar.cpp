// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <cmath>

namespace iq_quant::detail {
namespace {

float swiglu_one(float g, float u) noexcept {
    const float e = std::exp(-std::abs(g));
    const float silu = (g < 0.0f ? g * e : g) / (1.0f + e);
    constexpr float limit = std::numeric_limits<float>::max();
    return std::clamp(silu * u, -limit, limit);
}

void pack(const float* x, float amax, BlockQ8K& out) noexcept {
    if (amax == 0.0f) {
        out = {};
        return;
    }
    const float d = block_scale(amax);
    out.d = d;
    const bool tiny = d < std::numeric_limits<float>::min();
    const float inv = tiny ? 0.0f : 127.0f / amax;
    for (std::size_t i = 0; i < kBlockSize; i += kGroupSize) {
        int sum = 0;
        for (std::size_t j = i; j < i + kGroupSize; ++j) {
            const float scaled = tiny ? x[j] / d : x[j] * inv;
            const float q = std::clamp(std::nearbyint(scaled), -127.0f, 127.0f);
            out.qs[j] = static_cast<std::int8_t>(q);
            sum += out.qs[j];
        }
        out.bsums[i / kGroupSize] = static_cast<std::int16_t>(sum);
    }
}

void fused(const float* gate, const float* up, BlockQ8K* out, std::size_t blocks) noexcept {
    float tile[kBlockSize];
    for (std::size_t b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (std::size_t j = 0; j < kBlockSize; ++j) {
            const std::size_t i = b * kBlockSize + j;
            tile[j] = swiglu_one(gate[i], up[i]);
            amax = std::max(amax, std::abs(tile[j]));
        }
        pack(tile, amax, out[b]);
    }
}

void swiglu(const float* gate, const float* up, float* out, std::size_t blocks) noexcept {
    for (std::size_t i = 0; i < blocks * kBlockSize; ++i) {
        out[i] = swiglu_one(gate[i], up[i]);
    }
}

void quantize(const float* x, BlockQ8K* out, std::size_t blocks) noexcept {
    for (std::size_t b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (std::size_t i = 0; i < kBlockSize; ++i) {
            amax = std::max(amax, std::abs(x[i]));
        }
        pack(x, amax, out[b]);
        x += kBlockSize;
    }
}

} // namespace

const Kernels scalar{fused, swiglu, quantize};
} // namespace iq_quant::detail
