// SPDX-License-Identifier: MIT
#include "simd_softmax_cross_entropy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace simd_ce;
using Clock = std::chrono::steady_clock;

double checksum = 0;

template<class Function>
void measure(const char* name, Backend backend, std::size_t n, Function fn) {
    const auto run = [&](std::size_t iterations) {
        double result = 0;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            result += fn(i);
        }
        const auto stop = Clock::now();
        checksum += result;
        return std::chrono::duration<double, std::micro>(stop - start).count();
    };
    // Warm the rows and calibrate to at least 30 ms per timed sample.
    std::size_t iterations = 1;
    while (run(iterations) < 30000) {
        iterations *= 2;
    }
    std::array<double, 7> samples{};
    for (double& elapsed : samples) {
        elapsed = run(iterations) / static_cast<double>(iterations);
    }
    std::sort(samples.begin(), samples.end());
    const double us = samples[samples.size() / 2];
    std::cout << std::left << std::setw(30) << name << std::setw(12)
              << (backend == Backend::Scalar ? "Scalar" : "AVX2+FMA")
              << std::right << std::setw(8) << n << std::fixed << std::setprecision(2)
              << std::setw(14) << 1e6 / us << std::setw(14) << us << '\n';
}

void benchmark(std::size_t n) {
    std::vector<float> x(n), y(n);
    std::mt19937 gen(2026);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = static_cast<float>(static_cast<int>(gen() % 16385) - 8192) / 1024;
        y[i] = std::round(x[i] * 8) / 8;
    }
    for (Backend backend : {Backend::Scalar, Backend::AVX2}) {
        if (selected_backend(backend) != backend) {
            continue;
        }
        measure("cross_entropy_token", backend, n, [&](std::size_t i) {
            return cross_entropy_token(x.data(), n, static_cast<std::int64_t>(i % n), {}, backend);
        });
        measure("compare_logit_distributions", backend, n, [&](std::size_t) {
            const auto m = compare_logit_distributions(x.data(), y.data(), n, backend);
            return m.kl_ref_cand + m.kl_cand_ref + m.js_divergence + m.max_abs_diff + m.rmse
                   + m.cosine_similarity + m.top1_match + m.top5_overlap;
        });
    }
}
}  // namespace

int main() {
    std::cout << "Kernel                        Backend        Vocab      tokens/s      us/token\n";
    benchmark(32768);
    benchmark(131072);
    std::cout << "Checksum " << checksum << '\n';
    return std::isfinite(checksum) && checksum > 0 ? 0 : 1;
}
