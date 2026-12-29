// SPDX-License-Identifier: MIT
#include "ssm_scan.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace ssm_scan;
using Vec = std::vector<float>;

Vec samples(std::size_t n, float scale, float offset = 0) {
    Vec values(n);
    for (std::size_t i = 0; i < n; ++i)
        values[i] = offset + scale * std::sin(.137f * static_cast<float>(i + 1));
    return values;
}

template<class Step>
void measure(const char* label, Backend mode, const Vec& state, const Vec& output,
             std::size_t tokens, Step step) {
    using Clock = std::chrono::steady_clock;
    auto batch = [&](std::size_t count) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < count; ++i)
            if (!step()) std::abort();
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    std::size_t count = 1;
    while (batch(count) < 0.01) count *= 2;
    std::array<double, 9> seconds{};
    for (auto& time : seconds) time = batch(count) / static_cast<double>(count);
    std::sort(seconds.begin(), seconds.end());
    const double median = seconds[seconds.size() / 2];
    const double us = median * 1e6 / static_cast<double>(tokens);
    const double gbps = 2.0 * sizeof(float) * static_cast<double>(state.size()) / (1e9 * median);
    double checksum = 0;
    for (float value : state) checksum += value;
    for (float value : output) checksum += value;
    if (!std::isfinite(checksum)) std::abort();
    std::printf("%-26s %-10s %12.3f %12.3f %12.5f\n", label,
                mode == Backend::AVX2 ? "AVX2+FMA" : "Scalar", us, gbps, checksum);
}

void convolution(Backend mode) {
    constexpr std::size_t d = 4096, k = 4, t = 64;
    const auto w = samples(k * d, .2f), x = samples(d, .75f), input = samples(t * d, .75f);
    Vec state((k - 1) * d), y(d), chunk(t * d);
    Conv1d p{d, k, w};
    measure("conv decode 4096x4", mode, state, y, 1, [&] {
        return conv1d_decode_step(p, state, x, y, mode);
    });
    p.silu = true;
    measure("conv decode 4096x4 SiLU", mode, state, y, 1, [&] {
        return conv1d_decode_step(p, state, x, y, mode);
    });
    p.silu = false;
    measure("conv prefill 4096x4 T=64", mode, state, chunk, t, [&] {
        return conv1d_prefill_chunk(p, state, input, chunk, mode);
    });
}

void recurrence(Backend mode) {
    constexpr std::size_t d = 4096, s = 64;
    const auto decay = samples(d * s, .04f, .94f), b = samples(s, .1f), c = samples(s, .2f);
    const auto skip = samples(d, .1f), x = samples(d, .75f);
    const Recurrence p{decay, b, c, skip};
    Vec h(d * s), y(d);
    measure("ssm 4096x64", mode, h, y, 1, [&] {
        return ssm_recurrence_step(p, h, x, y, mode);
    });
}

void delta(Backend mode) {
    constexpr std::size_t heads = 32, dk = 128, dv = 128;
    const auto q = samples(heads * dk, .8f), k = samples(heads * dk, .6f), v = samples(heads * dv, .4f);
    const Vec alpha(heads, .98f), beta(heads, .25f);
    const GatedDelta p{heads, dk, dv, q, k, v, alpha, beta, true};
    Vec state(heads * dk * dv), out(heads * dv);
    measure("delta 32x128x128 L2", mode, state, out, 1, [&] {
        return gated_delta_step(p, state, out, mode);
    });
}
} // namespace

int main() {
    std::printf("%-26s %-10s %12s %12s %12s\n", "kernel", "backend", "us/token", "state GB/s", "checksum");
    for (auto mode : {Backend::Scalar, Backend::AVX2}) {
        if (!backend_available(mode)) continue;
        convolution(mode);
        recurrence(mode);
        delta(mode);
    }
}
