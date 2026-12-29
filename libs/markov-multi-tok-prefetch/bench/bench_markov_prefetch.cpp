// SPDX-License-Identifier: MIT
#include "markov_prefetch/trace.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace markov_prefetch;

constexpr std::uint32_t layers = 12;
constexpr std::uint32_t experts = 256;
constexpr std::uint32_t top_k = 8;
constexpr std::uint32_t top_r = 16;
constexpr double decay = 0.95;

double ns_per_layer(std::uint32_t tokens) {
    Predictor predictor({layers, experts, top_r, decay});
    ScheduleConfig policy;
    policy.max_prefetch_experts_per_layer = 0;
    replay(generate_trace({96, layers, experts, tokens, top_k}), predictor, policy);

    const auto trace = generate_trace({32, layers, experts, tokens, top_k}, {123});
    policy.max_prefetch_experts_per_layer = 8;
    Scheduler scheduler(predictor, policy);
    const auto pass = [&] {
        for (std::uint32_t b = 0; b < trace.shape().batches; ++b) {
            for (Layer l = 0; l < layers; ++l) {
                scheduler.begin_layer(l, trace.routes(b, l));
                scheduler.schedule(predictor);
            }
            scheduler.finish_batch();
        }
    };
    pass(); // Warm instruction and data caches before timing.
    constexpr unsigned repeats = 16;
    std::array<double, 7> times{};
    for (auto& time : times) {
        const auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < repeats; ++i) pass();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        time = std::chrono::duration<double, std::nano>(elapsed).count() /
               (repeats * trace.shape().batches * layers);
    }
    if (!scheduler.metrics().prefetch_hits) throw std::runtime_error("empty timed workload");
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void timings() {
    std::cout << "Prediction + scheduling (E=256, top_k=8, R=16, budget=8, threshold=0.10)\n"
              << "  M     ns/layer     us/layer\n";
    for (const auto tokens : {1u, 4u, 8u}) {
        const double ns = ns_per_layer(tokens);
        std::cout << std::setw(3) << tokens << std::setw(13) << std::fixed << std::setprecision(1)
                  << ns << std::setw(13) << std::setprecision(3) << ns / 1000 << '\n';
    }
}

void evaluate(const Trace& trace) {
    const auto& s = trace.shape();
    const ModelConfig model{s.layers, s.experts, (std::min)(top_r, s.experts), decay};
    ScheduleConfig policy;
    policy.bytes_per_expert = 1000000;
    policy.waste_penalty_ms = 0.1;
    constexpr std::array thresholds{0.10, 0.90, 0.97, 0.99};
    constexpr std::array budgets{2u, 4u, 8u, 16u};
    std::cout << "\nCold online replay (" << s.batches << " batches, " << s.layers
              << " layers, E=" << s.experts << ", top_k=" << s.top_k << ", M=" << s.tokens
              << ", R=" << model.top_r << ")\n"
              << "1 MB/expert, 1 ms/miss, 0.5 ms/layer, 0.1 ms/wasted request\n"
              << "  budget   threshold   hit_rate%   wasted_io_mb   net_stall_reduction%   Pareto\n";
    for (const auto& point : pareto_sweep(trace, model, policy, thresholds, budgets)) {
        const auto& m = point.metrics;
        std::cout << std::fixed << std::setprecision(2)
                  << std::setw(8) << point.config.max_prefetch_experts_per_layer
                  << std::setw(12) << point.config.min_prob_threshold
                  << std::setw(12) << 100 * m.hit_rate()
                  << std::setw(15) << static_cast<double>(m.wasted_bytes) / 1e6
                  << std::setw(23) << 100 * m.net_stall_reduction()
                  << std::setw(9) << (point.pareto ? "*" : "-") << '\n';
    }
    std::cout << "* = nondominated for higher hit rate and lower wasted I/O\n";
}

Trace workload(int argc, char** argv) {
    if (argc == 1) return generate_trace({256, layers, experts, 4, top_k});
    const std::string_view option(argv[1]);
    if (argc != 3 || (option != "--csv" && option != "--binary"))
        throw std::invalid_argument("usage: bench_markov_prefetch [--csv FILE | --binary FILE]");
    std::ifstream file(argv[2], std::ios::binary);
    if (!file) throw std::runtime_error("cannot open trace file");
    return read_trace(file, option == "--csv" ? TraceFormat::csv : TraceFormat::binary);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto trace = workload(argc, argv);
        timings();
        evaluate(trace);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
