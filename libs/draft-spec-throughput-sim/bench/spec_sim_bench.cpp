#include "profiles.hpp"
#include "spec_sim/optimizer.hpp"
#include "spec_sim/simulate.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {

using Clock = std::chrono::steady_clock;

struct Batch {
    unsigned scenarios = 0;
    double rate_sum = 0.0;
    double speedup_sum = 0.0;
};

Batch sweep(std::span<const spec_sim::Tree> grid) {
    Batch batch;
    for (unsigned knee : {4u, 6u, 8u, 10u, 12u, 14u, 16u, 18u}) {
        for (double slope : {45.0, 80.0, 100.0, 170.0}) {
            for (double eviction : {2.0, 5.0, 9.0, 18.0}) {
                for (double scale : {0.6, 1.0, 1.4, 2.0}) {
                    const examples::Profile profile(knee, slope, eviction, scale);
                    for (const auto& regime : examples::regimes) {
                        const spec_sim::Model model(profile.view(), regime.acceptance);
                        const auto solution = spec_sim::optimize(model, grid);
                        const auto rate = solution.best.tokens_per_second;
                        batch.rate_sum += rate;
                        batch.speedup_sum += rate / model.baseline().tokens_per_second;
                        ++batch.scenarios;
                    }
                }
            }
        }
    }
    return batch;
}

} // namespace

int main() {
    const auto grid = spec_sim::enumerate_trees();
    const examples::Profile profile;
    std::cout << std::fixed << std::setprecision(3)
              << "trees=" << grid.size() << "  tokens/simulation=100000  seed=2026\n";
    for (const auto& regime : examples::regimes) {
        const spec_sim::Model model(profile.view(), regime.acceptance);
        const auto plan = spec_sim::optimize(model, grid).best;
        const auto mc = spec_sim::simulate(model, plan.tree, plan.allocation.draft_slots,
                                           100'000, 2026);
        const double error = std::abs(mc.tokens_per_second / plan.tokens_per_second - 1.0);
        std::cout << regime.name << "  K*=" << plan.tree.depth() << " M*=" << plan.tree.width()
                  << " S*=" << plan.allocation.draft_slots << " positions=" << plan.tree.positions()
                  << "  tok/s=" << plan.tokens_per_second
                  << "  AR=" << model.baseline().tokens_per_second
                  << "  speedup=" << plan.tokens_per_second / model.baseline().tokens_per_second
                  << "x  MC=" << mc.tokens_per_second << "  error=" << error * 100 << "%\n";
        if (error >= 0.01) {
            return 1;
        }
    }

    std::array<double, 5> times{};
    Batch batch;
    for (auto& seconds : times) {
        const auto start = Clock::now();
        const auto sample = sweep(grid);
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (batch.scenarios && sample.rate_sum != batch.rate_sum) {
            return 1;
        }
        batch = sample;
    }
    std::ranges::sort(times);
    const double median = times[times.size() / 2];
    std::cout << "scenarios/batch=" << batch.scenarios << "  batches=" << times.size()
              << "  median_ms=" << median * 1e3
              << "  us/scenario=" << median * 1e6 / batch.scenarios
              << "  scenarios/s=" << batch.scenarios / median
              << "\nmean_optimal_tok/s=" << batch.rate_sum / batch.scenarios
              << "  mean_speedup=" << batch.speedup_sum / batch.scenarios << "x\n";
    return 0;
}
