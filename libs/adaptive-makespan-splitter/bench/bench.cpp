// SPDX-License-Identifier: MIT
#include "makespan/simulator.hpp"
#include "../examples/workloads.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

void latency(std::uint32_t scale) {
    std::array<makespan::Layer, workloads::regimes.size() * workloads::Trace{}.size()> cases{};
    auto out = cases.begin();
    for (const auto& regime : workloads::regimes) {
        for (auto layer : workloads::trace(regime)) {
            layer.vram_hits *= scale;
            layer.ram_hits *= scale;
            layer.nvme_misses *= scale;
            *out++ = layer;
        }
    }

    constexpr int passes = 1000;
    constexpr auto calls = passes * cases.size();
    std::uint64_t checksum = 0;
    std::array<double, 9> trials{};
    using Clock = std::chrono::steady_clock;
    for (double& ns : trials) {
        const auto start = Clock::now();
        for (int repeat = 0; repeat < passes; ++repeat) {
            for (const auto& layer : cases) {
                const auto split = makespan::solve_layer_split(layer);
                checksum += split.k_cpu;
            }
        }
        const auto elapsed = Clock::now() - start;
        ns = std::chrono::duration<double, std::nano>(elapsed).count() / calls;
    }
    std::sort(trials.begin(), trials.end());
    std::cout << "solve_layer_split  M=" << std::setw(10) << 100U * scale
              << "  " << std::setw(7) << trials[trials.size() / 2] << " ns/layer"
              << "  checksum " << checksum << '\n';
}

void table() {
    std::cout << "\n40 serial layers, 20-95% VRAM hits, simulated ms/round\n"
              << std::left << std::setw(17) << "Regime" << std::right;
    for (std::string_view header : {"0%", "30%", "50%", "100%", "Optimal", "Online", "Speedup"}) {
        std::cout << std::setw(10) << header;
    }
    std::cout << '\n';
    for (const auto& regime : workloads::regimes) {
        const auto layers = workloads::trace(regime);
        std::cout << std::left << std::setw(17) << regime.name << std::right;
        double best = std::numeric_limits<double>::infinity();
        for (double pct : {0.0, 30.0, 50.0, 100.0}) {
            const double ms = makespan::simulate_static_round(layers, pct) / 1000.0;
            best = std::min(best, ms);
            std::cout << std::setw(10) << ms;
        }
        const double optimum = makespan::simulate_optimal_round(layers) / 1000.0;
        makespan::OnlineSimulator simulation;
        const double online = simulation.simulate_round(layers) / 1000.0;
        std::cout << std::setw(10) << optimum << std::setw(10) << online
                  << std::setw(9) << (best / online - 1.0) * 100.0 << "%\n";
    }
    std::cout << "Speedup = 100 * (best listed fixed time / cold-start online time - 1)\n";
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(2)
              << "Median of 9 trials, 200000 solves each\n";
    latency(1);
    latency(10'000'000);
    table();
}
