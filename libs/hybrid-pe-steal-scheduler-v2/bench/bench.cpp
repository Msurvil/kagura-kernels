// SPDX-License-Identifier: MIT
#include "hybrid/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t trials = 400;
constexpr std::size_t items = 4096;
constexpr std::size_t grain = 8;
using Samples = std::array<double, trials>;

struct alignas(64) Checksum {
    std::uint64_t value = 0;
};

struct Latency {
    double p50;
    double p99;
    double jitter() const { return p99 - p50; }
};

Latency summarize(Samples& samples) {
    std::sort(samples.begin(), samples.end());
    return {samples[trials / 2 - 1], samples[99 * trials / 100 - 1]};
}

void report(const char* label, Latency latency) {
    std::cout << std::left << std::setw(20) << label << "p50 " << latency.p50
              << " us   p99 " << latency.p99 << " us   p99-p50 " << latency.jitter() << " us\n";
}

} // namespace

int main() {
    hybrid::ThreadPool pool(hybrid::TopologyConfig::synthetic(2, 3, 1, 1.8, 1.0));
    const auto cores = pool.topology().workers();
    std::array<Checksum, 4> sums{};
    auto run = [&](std::size_t trial, bool weighted) {
        // Every eleventh layer has a cluster of expensive items at the end.
        // E workers spend 1.8 times as many iterations on an equivalent item.
        const bool skewed = trial % 11 == 0;
        auto job = [&](std::size_t i, std::size_t worker) {
            const unsigned cost = skewed && i >= items * 7 / 8 ? 9u : 1u;
            const bool fast = cores[worker].kind == hybrid::CoreKind::performance;
            const unsigned steps = (fast ? 240u : 432u) * cost;
            std::uint64_t x = (trial + 1) * items + i;
            for (unsigned j = 0; j < steps; ++j) {
                x = (x ^ (x >> 13)) * 0x9e3779b97f4a7c15ULL + j;
            }
            sums[worker].value += x;
        };
        const auto start = Clock::now();
        if (weighted) pool.parallel_for_weighted(items, job, grain);
        else pool.parallel_for_static(items, job);
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        return elapsed.count();
    };

    Samples uniform{}, stealing{};
    pool.begin_round();
    for (std::size_t i = 0; i < 20; ++i) {
        run(i, false);
        run(i, true);
    }
    for (std::size_t i = 0; i < trials; ++i) {
        if (i % 2 == 0) {
            uniform[i] = run(i, false);
            stealing[i] = run(i, true);
        } else {
            stealing[i] = run(i, true);
            uniform[i] = run(i, false);
        }
    }
    pool.end_round();

    const auto baseline = summarize(uniform);
    const auto scheduled = summarize(stealing);
    std::cout << std::fixed << std::setprecision(2)
              << "Simulated 2P + 2E active, 1E reserved, P:E = 1.8:1, " << items
              << " items, grain " << grain << ", " << trials << " paired layers\n";
    report("uniform static", baseline);
    report("weighted + steal", scheduled);
    if (baseline.jitter() > 0) {
        std::cout << "Tail-jitter reduction "
                  << (1.0 - scheduled.jitter() / baseline.jitter()) * 100.0 << "%\n";
    } else {
        std::cout << "Tail-jitter reduction undefined (zero baseline jitter)\n";
    }
    std::uint64_t checksum = 0;
    for (const auto& sum : sums) checksum += sum.value;
    std::cout << "Checksum " << checksum << '\n';
}
