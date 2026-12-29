// SPDX-License-Identifier: MIT
#pragma once

#include <lmhead/lmhead.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <type_traits>
#include <vector>

namespace reference {
using namespace lmhead;

// Test-only dense projection. Compute a second, left-to-right FP32 dot over
// dequantized values for the full vocabulary comparison.
inline float half(std::uint16_t bits) {
    const int e = (bits >> 10) & 31;
    const int f = bits & 1023;
    const float mag = std::ldexp(static_cast<float>(e ? 1024 + f : f), (e ? e : 1) - 25);
    return (bits & 0x8000) ? -mag : mag;
}

struct Dense {
    std::vector<Token> logits;
    std::vector<Token> sequential;
    double normalizer;
};

template<class W, class X>
Dense project(std::span<const W> weights, std::span<const X> x, bool sequential = false) {
    constexpr bool packed = std::is_same_v<X, Q8_0>;
    constexpr bool quantized = std::is_same_v<W, Q8_0>;
    const auto vocab = weights.size() / (quantized ? blocks_per_row : hidden_size);
    Dense result;
    result.logits.resize(vocab);
    if (sequential) result.sequential.resize(vocab);
    for (std::size_t v = 0; v < vocab; ++v) {
        float a[8]{};
        float serial = 0;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const auto offset = v * blocks_per_row + b;
            float dw = 1, dx = 1;
            if constexpr (quantized) dw = half(weights[offset].scale);
            if constexpr (packed) dx = half(x[b].scale);
            for (std::size_t g = 0; g < block_size; g += 4) {
                float group = 0;
                for (std::size_t j = g; j < g + 4; ++j) {
                    float w, state;
                    if constexpr (quantized) w = static_cast<float>(weights[offset].codes[j]);
                    else w = std::bit_cast<float>(static_cast<unsigned>(
                                 weights[offset * block_size + j].bits) << 16);
                    if constexpr (packed) state = static_cast<float>(x[b].codes[j]);
                    else state = x[b * block_size + j];
                    if (sequential) serial += (dw * w) * (dx * state);
                    if constexpr (packed) group += w * state;
                    else a[j % 8] = std::fma(dw * w, state, a[j % 8]);
                }
                if constexpr (packed) a[g / 4] = std::fma(group, dw * dx, a[g / 4]);
            }
        }
        for (std::size_t stride = 4; stride != 0; stride /= 2)
            for (std::size_t i = 0; i < stride; ++i) a[i] += a[i + stride];
        result.logits[v] = {static_cast<std::uint32_t>(v), a[0]};
        if (sequential) result.sequential[v] = {static_cast<std::uint32_t>(v), serial};
    }
    const auto order = [](Token l, Token r) {
        return l.logit == r.logit ? l.id < r.id : l.logit > r.logit;
    };
    std::sort(result.logits.begin(), result.logits.end(), order);
    if (sequential) std::sort(result.sequential.begin(), result.sequential.end(), order);
    const long double peak = result.logits.front().logit;
    long double sum = 0;
    for (auto t : result.logits) sum += std::exp(static_cast<long double>(t.logit) - peak);
    result.normalizer = static_cast<double>(peak + std::log(sum));
    return result;
}
} // namespace reference
