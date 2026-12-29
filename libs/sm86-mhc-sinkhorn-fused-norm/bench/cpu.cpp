// SPDX-License-Identifier: MIT
#include "../support/data.hpp"

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
using sample::BF;
using sample::bench_config;

template<bool Fused>
double measure(const sample::Data<BF>& d, std::vector<BF>& x) {
    using Clock = std::chrono::steady_clock;
    const auto c = d.config;
    std::vector<float> scratch(Fused ? 0 : x.size());
    std::vector<BF> norm(c.m * c.h);
    mhc::Matrix<float> matrix;
    const mhc::Pre<BF> pre{x.data(), d.weight.data(), norm.data(), &matrix};
    const mhc::Post<BF> post{x.data(), norm.data(), x.data(), &matrix};
    std::array<double, 15> samples{};
    for (int trial = -2; trial < int(samples.size()); ++trial) {
        std::copy(d.x.begin(), d.x.end(), x.begin());
        const auto begin = Clock::now();
        for (int layer = 0; layer < sample::layers; ++layer) {
            if constexpr (Fused) {
                mhc::mhc_sinkhorn_pre_rmsnorm(c, d.layer, pre);
                mhc::mhc_post_expand_residual(c, d.layer, post);
            } else {
                mhc::split_pre(c, d.layer, pre, scratch.data());
                mhc::split_post(c, d.layer, post, scratch.data());
            }
        }
        const auto elapsed = Clock::now() - begin;
        if (trial >= 0) samples[trial] = std::chrono::duration<double, std::micro>(elapsed).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
}  // namespace

int main() try {
    const sample::Data<BF> d(bench_config);
    auto split = d.x, fused = d.x;
    const double baseline = measure<false>(d, split);
    const double optimized = measure<true>(d, fused);
    const double error = sample::max_error(split, fused);
    sample::require(error < 1e-3, "40-layer CPU output mismatch");
    std::cout << std::fixed << std::setprecision(2)
              << "CPU BF16  layers=" << sample::layers << " M=" << d.config.m
              << " H=" << d.config.h << " iterations=" << d.config.sinkhorn_iters
              << "  median of 15 rounds\nSplit " << baseline << " us/round\nFused "
              << optimized << " us/round\nSpeedup " << baseline / optimized
              << "x  max_abs_err=" << std::scientific << error << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
