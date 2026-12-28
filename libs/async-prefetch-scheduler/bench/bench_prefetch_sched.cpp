// SPDX-License-Identifier: MIT
#include "aps/simulator.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace aps;
using Clock = std::chrono::steady_clock;

// Amortize clock reads across a batch. Resolve, complete and release outside
// the timed interval. Every timed call has eight distinct, nonresident IDs.
double planning_ns(const Trace& trace, const ResidentSet& cache) {
    constexpr std::size_t batch = 128;
    const auto shape = trace.shape;
    std::array<double, 9> samples{};
    std::vector<PrefetchScheduler> schedulers;
    schedulers.reserve(batch);
    for (std::size_t i = 0; i < batch; ++i) schedulers.emplace_back(shape, shape.top_k);
    std::array<Route, batch> ranked{};
    const auto calls = batch * (shape.num_layers - 1);

    for (auto& sample : samples) {
        Clock::duration elapsed{};
        std::size_t issued = 0;
        for (Layer l = 0; l < shape.num_layers; ++l) {
            for (std::size_t i = 0; i < batch; ++i) {
                const auto work = schedulers[i].begin_layer(l, trace.at(i, l), cache);
                for (const auto& pin : work.pinned) schedulers[i].complete(pin);
                if (l + 1 < shape.num_layers) ranked[i] = trace.at(i, l + 1);
            }
            if (l + 1 < shape.num_layers) {
                const auto start = Clock::now();
                for (std::size_t i = 0; i < batch; ++i) {
                    issued += schedulers[i].plan(ranked[i], cache).size();
                }
                elapsed += Clock::now() - start;
            }
            for (auto& scheduler : schedulers) scheduler.end_layer();
        }
        if (issued != calls * shape.top_k) throw std::logic_error("unexpected issue count");
        sample = std::chrono::duration<double, std::nano>(elapsed).count() / static_cast<double>(calls);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct Workload {
    std::uint64_t gb_s;
    Cycle latency_us;
    Cycle compute_us;
};

void row(std::string_view strategy, const SimulationResult& r) {
    std::cout << std::left << std::setw(11) << strategy << std::right << std::fixed
              << std::setprecision(2) << std::setw(8) << r.prefetch_hit_rate * 100
              << std::setw(10) << r.useful_bytes_ratio * 100
              << std::setprecision(1) << std::setw(13) << static_cast<double>(r.wasted_io_bytes) / 1048576.0
              << std::setw(12) << r.total_stall_ms << std::setprecision(2)
              << std::setw(10) << r.effective_tok_s << std::setprecision(3)
              << std::setw(9) << r.speedup << "x\n";
}

void compare(Shape shape) {
    const auto trace = make_trace(shape, 512);
    const ResidentSet cache(shape);
    MarkovTransitionPredictor markov(shape);
    WindowMomentumPredictor momentum(shape);
    OracleLookaheadPredictor oracle(shape);
    std::cout << "\n" << shape.num_experts << " experts, " << shape.num_layers
              << " layers | plan median " << std::fixed << std::setprecision(1)
              << planning_ns(trace, cache) << " ns/layer\n";
    for (auto w : std::array<Workload, 3>{{{4, 40, 450}, {16, 12, 350}, {32, 5, 450}}}) {
        SimulationConfig cfg;
        cfg.bandwidth_bytes_per_second = w.gb_s * 1'000'000'000;
        cfg.queue_latency_cycles = w.latency_us * 1000;
        cfg.compute_cycles = w.compute_us * 1000;
        std::cout << "  " << w.gb_s << " GB/s, " << w.latency_us << " us queue, "
                  << w.compute_us << " us compute\n"
                  << "Strategy      Hit %  Useful %    Waste MiB    Stall ms     tok/s   Speedup\n";
        row("Demand", simulate(trace, cfg, nullptr, &cache));
        row("Markov", simulate(trace, cfg, &markov, &cache));
        row("Momentum", simulate(trace, cfg, &momentum, &cache));
        row("Oracle", simulate(trace, cfg, &oracle, &cache));
    }
}

} // namespace

int main() {
    std::cout << "512 tokens | seed 42 | Zipf 1.1 | transition 65% | repeat 15%\n"
              << "top-8 | 8 slots/bank | 1 MiB/expert | empty resident cache | 1 GHz\n";
    for (auto shape : std::array<aps::Shape, 3>{{{32, 64, 8}, {48, 128, 8}, {64, 256, 8}}}) {
        compare(shape);
    }
}
