#include "entropy_probe/dashboard.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::size_t layers = 40;
constexpr std::size_t experts = 64;
constexpr std::size_t tokens = 100'000;
constexpr std::size_t runs = 9;
using Trace = std::vector<std::uint8_t>;
using Samples = std::array<double, runs>;
using Clock = std::chrono::steady_clock;

Trace make_trace() {
    std::mt19937_64 rng(2026);
    std::array<std::uint64_t, experts> cumulative{};
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < experts; ++i) {
        sum += 1'000'000 / (i + 1);
        cumulative[i] = sum;
    }
    Trace trace(tokens * layers);
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t layer = 0; layer < layers; ++layer) {
            const auto sample = rng();
            std::size_t expert = sample % experts;
            if (layer >= 10 && layer < 20) {
                const auto it = std::upper_bound(cumulative.begin(), cumulative.end(), sample % sum);
                expert = static_cast<std::size_t>(it - cumulative.begin());
            } else if (layer >= 20 && layer < 30) {
                expert = sample % (experts - 2 * (layer - 19));
            } else if (layer >= 30 && rng() % 100 < (layer - 29) * 9) {
                expert = layer;
            }
            trace[token * layers + layer] = static_cast<std::uint8_t>(expert);
        }
    }
    return trace;
}

double median(Samples values) {
    std::sort(values.begin(), values.end());
    return values[runs / 2];
}

} // namespace

int main() {
    const auto trace = make_trace();
    entropy_probe::Probe probe(layers, experts, true);
    entropy_probe::Analyzer analyzer(experts);
    Samples elapsed{}, analysis{};
    double checksum = 0.0;
    for (std::size_t run = 0; run <= runs; ++run) {
        probe.clear();
        const auto start = Clock::now();
        for (std::size_t token = 0; token < tokens; ++token) {
            const auto phase = token < tokens / 4 ? entropy_probe::Phase::prefill
                                                  : entropy_probe::Phase::decode;
            for (std::size_t layer = 0; layer < layers; ++layer) {
                if (!probe.record(layer, trace[token * layers + layer], phase)) {
                    throw std::runtime_error("rejected route");
                }
            }
        }
        const auto recorded = Clock::now();
        double score = 0.0;
        for (std::size_t layer = 0; layer < layers; ++layer) {
            const auto stats = analyzer.analyze(probe, layer).value();
            if (stats.total != tokens) {
                throw std::runtime_error("incorrect route count");
            }
            score += stats.entropy + stats.gini + stats.cv + stats.zipf.value().alpha;
        }
        const auto finished = Clock::now();
        if (run == 0) {
            checksum = score;
        } else {
            if (score != checksum) {
                throw std::runtime_error("non-reproducible analysis");
            }
            elapsed[run - 1] = std::chrono::duration<double>(finished - start).count();
            analysis[run - 1] = std::chrono::duration<double>(finished - recorded).count();
        }
    }
    const double seconds = ::median(elapsed);
    constexpr double routes = static_cast<double>(layers * tokens);
    std::cout << std::fixed << std::setprecision(3)
              << "# Entropy probe benchmark\n\n"
              << layers << " layers x " << tokens << " tokens, " << experts
              << " experts, phase split, median of " << runs << " runs after one warm-up.\n\n"
              << "- Analysis throughput (record + analyze): " << routes / seconds / 1e6
              << " Mtokens/s (one route per layer per token)\n"
              << "- End-to-end latency: " << seconds * 1e3 << " ms, "
              << seconds * 1e9 / routes << " ns/route\n"
              << "- Analysis of " << layers << " accumulated histograms: "
              << ::median(analysis) * 1e6 << " us\n"
              << "- Checksum: " << checksum << "\n\n"
              << entropy_probe::markdown_dashboard(probe);
}
