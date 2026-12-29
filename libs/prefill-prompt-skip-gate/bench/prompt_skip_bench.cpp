#include "prompt_skip/estimate.hpp"
#include "prompt_skip/gate.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr std::size_t width = 128;
constexpr std::size_t experts = 8;
constexpr std::size_t max_length = 65536;
constexpr std::size_t layer = 24;
constexpr std::size_t samples = 31;

// Two FLOPs per multiply-add, two bytes per weight, one expert per row.
// Full-context K/V projections and shared attention weights are fixed costs.
prompt_skip::CostModel layer_model(std::uint64_t length) {
    constexpr std::uint64_t d = width;
    constexpr std::uint64_t hidden = 4 * d;
    constexpr std::uint64_t expert_weights = 3 * d * hidden;
    return {{4 * length * d * d, 8 * d * d},
            {4 * d * d + 2 * expert_weights, 2 * expert_weights}, 4 * d};
}

void generate(std::vector<float>& tokens, std::vector<float>& deltas,
              std::vector<float>& probabilities) {
    std::mt19937 gen(2026);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<float>(static_cast<int>(gen() % 4097) - 2048) / 2048.0f;
        deltas[i] = static_cast<float>(static_cast<int>(gen() % 4097) - 2048) / 8192.0f;
    }
    for (std::size_t i = 0; i < probabilities.size(); i += experts) {
        float sum = 0;
        auto row = std::span(probabilities).subspan(i, experts);
        for (auto& p : row) {
            p = static_cast<float>(1 + gen() % 256);
            sum += p;
        }
        for (auto& p : row) {
            p /= sum;
        }
    }
}

} // namespace

int main() {
    using Clock = std::chrono::steady_clock;
    using Microseconds = std::chrono::duration<double, std::micro>;
    std::vector<float> x(max_length * width), delta(x.size()), p(max_length * experts);
    generate(x, delta, p);
    prompt_skip::Gate gate({}, max_length);
    std::uint64_t checksum = 0;
    std::cout << "backend=" << (prompt_skip::avx2_available() ? "AVX2" : "scalar")
              << " width=" << width << " experts=" << experts << " layer=" << layer
              << " samples=" << samples << " seed=2026\n"
              << "length   kept  median_us     p95_us   Mtok/s  salience%  FLOPs_saved%  weights_saved%\n";
    for (std::size_t n = 256; n <= max_length; n *= 2) {
        const prompt_skip::Features f{width, experts, std::span(x).first(n * width),
                                     std::span(p).first(n * experts),
                                     std::span(delta).first(n * width)};
        for (int i = 0; i < 5; ++i) {
            (void)gate.route(n, layer, f);
        }
        const auto batch = max_length / n;
        std::array<double, samples> times{};
        for (auto& us : times) {
            const auto start = Clock::now();
            for (std::size_t i = 0; i < batch; ++i) {
                auto plan = gate.route(n, layer, f);
                checksum += plan.indices[plan.indices.size() / 2];
            }
            us = Microseconds(Clock::now() - start).count() / static_cast<double>(batch);
        }
        std::sort(times.begin(), times.end());
        const auto median = times[samples / 2];
        const auto p95 = times[(95 * samples + 99) / 100 - 1];
        const auto plan = gate.route(n, layer, f);
        const auto savings = prompt_skip::estimate(plan.keep_mask, layer_model(n));
        std::cout << std::fixed << std::setprecision(3)
                  << std::setw(6) << n << std::setw(7) << plan.indices.size()
                  << std::setw(11) << median << std::setw(11) << p95
                  << std::setprecision(2) << std::setw(9) << static_cast<double>(n) / median
                  << std::setw(11) << plan.diagnostics.retained_salience * 100
                  << std::setw(14) << savings.flop_reduction_pct()
                  << std::setw(16) << savings.weight_reduction_pct() << '\n';
    }
    std::cout << "checksum=" << checksum << '\n';
}
