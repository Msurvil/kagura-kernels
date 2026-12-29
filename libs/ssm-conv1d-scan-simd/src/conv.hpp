// SPDX-License-Identifier: MIT
#pragma once

#include "ssm_scan.hpp"

#include <cmath>

namespace ssm_scan::detail {
namespace {

struct ScalarConv {
    using Value = float;
    static constexpr std::size_t width = 1;
    static float load(const float* p) noexcept { return *p; }
    static void store(float* p, float x) noexcept { *p = x; }
    static float madd(float a, float b, float c) noexcept { return a * b + c; }
    static float silu(float x) noexcept {
        const float e = std::exp(-std::abs(x));
        return (x < 0 ? x * e : x) / (1.0f + e);
    }
};

// One channel block owns its history for this run. Shift the raw
// samples before storing y so x and y can be the same array.
template<class Ops, std::size_t K, bool Silu>
inline void conv_block(const Conv1d& p, float* state, const float* x, float* y,
                       std::size_t tokens, std::size_t c) noexcept {
    using V = typename Ops::Value;
    const auto d = p.channels;
    V history[K - 1];
    V weights[K];
    for (std::size_t i = 0; i < K - 1; ++i) history[i] = Ops::load(state + i * d + c);
    for (std::size_t i = 0; i < K; ++i) weights[i] = Ops::load(p.weights.data() + i * d + c);
    const V bias = p.bias.empty() ? V{} : Ops::load(p.bias.data() + c);

    for (std::size_t t = 0; t < tokens; ++t) {
        const V sample = Ops::load(x + t * d + c);
        V sum = bias;
        for (std::size_t i = 0; i < K - 1; ++i) {
            sum = Ops::madd(history[i], weights[i], sum);
        }
        sum = Ops::madd(sample, weights[K - 1], sum);
        for (std::size_t i = 1; i < K - 1; ++i) history[i - 1] = history[i];
        history[K - 2] = sample;
        if constexpr (Silu) sum = Ops::silu(sum);
        Ops::store(y + t * d + c, sum);
    }
    for (std::size_t i = 0; i < K - 1; ++i) Ops::store(state + i * d + c, history[i]);
}

template<class Ops, std::size_t K, bool Silu>
void conv_channels(const Conv1d& p, float* state, const float* x, float* y,
                   std::size_t tokens) noexcept {
    const auto block = [&](std::size_t count) {
        std::size_t c = 0;
        for (; c + Ops::width <= p.channels; c += Ops::width)
            conv_block<Ops, K, Silu>(p, state, x, y, count, c);
        for (; c < p.channels; ++c)
            conv_block<ScalarConv, K, Silu>(p, state, x, y, count, c);
    };
    if (tokens == 1) {
        block(1);
        return;
    }
    // Short runs bound the number of strided input and output streams.
    constexpr std::size_t run = 4;
    while (tokens >= run) {
        block(run);
        x += run * p.channels;
        y += run * p.channels;
        tokens -= run;
    }
    if (tokens) block(tokens);
}

template<class Ops>
void conv(const Conv1d& p, float* state, const float* x, float* y,
          std::size_t tokens) noexcept {
    const auto run = [&]<std::size_t K>() {
        if (p.silu) conv_channels<Ops, K, true>(p, state, x, y, tokens);
        else conv_channels<Ops, K, false>(p, state, x, y, tokens);
    };
    switch (p.kernel_size) {
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 8: run.template operator()<8>(); break;
    }
}

} // namespace
} // namespace ssm_scan::detail
