#include "remat/planner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>

int main() {
    using namespace remat;
    constexpr unsigned seed = 81357;
    constexpr std::size_t n = 12;
    constexpr Amount unit = 64 * 1024;
    constexpr int iterations = 8;
    std::mt19937 rng(seed);

    // Residual chain with a second dependency chosen from earlier stages.
    std::array<std::array<Id, 2>, n> parents{}, needs{};
    std::array<Node, n + 1> nodes{};
    std::array<Backward, n> steps{};
    nodes[0].kind = Kind::input;
    Amount total = 0;
    for (Id i = 1; i <= n; ++i) {
        const Id side = i == 1 ? 0 : rng() % (i - 1);
        parents[i - 1] = {i - 1, side};
        nodes[i] = {Ids(parents[i - 1]).first(i == 1 ? 1 : 2),
                    (1 + rng() % 5) * unit, 10 + rng() % 91};
        total += nodes[i].bytes;
        needs[n - i] = {i, side};
        steps[n - i].needs = needs[n - i];
    }
    Planner planner({nodes, steps});
    std::array<Instruction, n * (n + 1)> code{};
    std::array<Value, 2 * code.size()> operands{};
    std::array<double, 9> samples{};
    std::cout << "exact frontier   seed=" << seed << "   operations=" << n
              << "   backward=" << n << "   batches=" << samples.size()
              << "   plans/batch=" << iterations << '\n'
              << "saved_KiB  temp_KiB  replay_cost  replays  us/plan  plans/s\n";

    Amount previous = std::numeric_limits<Amount>::max();
    for (Amount budget = 0; budget <= total; budget += unit) {
        const auto point = planner.select(budget);
        const auto emission = planner.emit(code, operands);
        if (!point.optimal || !emission.written || point.saved_bytes > budget ||
            point.replay_cost > previous) {
            return 1;
        }
        // Increasing budget and exact minimization make any cost tie dominated.
        if (point.replay_cost == previous) {
            continue;
        }
        previous = point.replay_cost;
        for (auto& sample : samples) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < iterations; ++i) {
                const auto plan = planner.select(budget);
                const auto out = planner.emit(code, operands);
                if (!out.written || plan.replay_cost != previous ||
                    out.peak_replay_bytes != emission.peak_replay_bytes) {
                    return 1;
                }
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            sample = std::chrono::duration<double, std::micro>(elapsed).count() / iterations;
        }
        std::sort(samples.begin(), samples.end());
        const double us = samples[samples.size() / 2];
        std::cout << std::setw(9) << point.saved_bytes / 1024
                  << std::setw(10) << emission.peak_replay_bytes / 1024
                  << std::setw(13) << point.replay_cost
                  << std::setw(9) << point.instruction_count - n
                  << std::fixed << std::setprecision(2) << std::setw(9) << us
                  << std::setprecision(0) << std::setw(9) << 1e6 / us << '\n';
    }
    return previous == 0 ? 0 : 1;
}
