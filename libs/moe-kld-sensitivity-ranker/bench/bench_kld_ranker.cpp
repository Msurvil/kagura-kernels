// SPDX-License-Identifier: MIT
#include <moe_kld/ranker.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {
using namespace moe_kld;

constexpr std::uint64_t gib = 1ULL << 30;
constexpr std::uint64_t slot_unit = (1ULL << 20) / 5;

Problem make_problem(std::size_t layers) {
    Problem p{{}, {}, 43 * slot_unit, 33 * slot_unit, 0, 22};
    for (std::size_t l = 0; l < layers; ++l) {
        const double exponent = 0.45 + 0.95 * static_cast<double>((l * 17) % 41) / 40.0;
        const double sensitivity = 0.01 * std::pow(200.0, static_cast<double>((l * 23) % 61) / 60.0);
        p.delta_kld.push_back(sensitivity);
        auto& row = p.frequencies.emplace_back();
        for (int rank = 1; rank <= 256; ++rank) {
            row.push_back(std::pow(rank + 0.5, -exponent));
        }
    }
    return p;
}

using Solver = Allocation (*)(const Problem&, Weights);

double measure(const Problem& p, std::string_view name, Solver solve) {
    using Clock = std::chrono::steady_clock;
    constexpr Weights weights{1, 1};
    Allocation result = solve(p, weights); // Warm up before taking the median.
    std::array<double, 5> times{};
    for (auto& microseconds : times) {
        const auto start = Clock::now();
        auto next = solve(p, weights);
        const auto end = Clock::now();
        microseconds = std::chrono::duration<double, std::micro>(end - start).count();
        if (next != result) {
            throw std::logic_error("nondeterministic output");
        }
    }
    std::sort(times.begin(), times.end());
    if (result.bytes_used > p.vram_budget_bytes ||
        std::any_of(result.layers.begin(), result.layers.end(), [&](const auto& l) {
            return l.k_lo < p.min_dyn || l.k_hi + l.k_lo > p.frequencies.front().size();
        })) {
        throw std::logic_error("invalid benchmark allocation");
    }
    const double max_kld = std::accumulate(p.delta_kld.begin(), p.delta_kld.end(), 0.0);
    std::cout << std::setw(6) << p.frequencies.size() << std::setw(6) << p.vram_budget_bytes / gib
              << "   " << std::left << std::setw(10) << name << std::right
              << std::fixed << std::setprecision(3) << std::setw(12)
              << 100 * result.expected_kld_saved / max_kld << std::setw(12)
              << 100 * result.mean_vram_hit << std::setw(13) << result.utility
              << std::setprecision(1) << std::setw(13) << times[times.size() / 2] << '\n';
    return result.utility;
}
} // namespace

int main() {
    std::cout << "256 experts/layer, min_dyn=22, ~8.6/6.6 MiB, weights=(1,1), median of 5\n"
              << "Layers   GiB   Solver     KLD saved %  VRAM hit %      Utility     Solve us\n";
    for (std::size_t layers : {40u, 61u}) {
        auto p = make_problem(layers);
        for (unsigned budget : {12u, 16u, 24u, 32u}) {
            p.vram_budget_bytes = budget * gib;
            const auto uniform = measure(p, "Uniform", solve_uniform);
            const auto greedy = measure(p, "Greedy", solve_greedy_marginal);
            const auto exact = measure(p, "Exact DP", solve_exact_dp);
            if (exact < greedy || greedy < uniform) {
                throw std::logic_error("utility ordering failed");
            }
        }
    }
}
