#include "mem_plan/report.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

mem_plan::Problem topology(unsigned layers) {
    using namespace mem_plan;
    Problem p;
    p.hardware = {0, 64 * GiB, 256 * GiB, GiB, 6 * GiB, 12 * GiB};
    p.model.fixed_vram = GiB;
    p.model.fixed_pinned = 128 * MiB;
    p.model.fixed_pageable = GiB;
    p.request.context_tokens = 8192;
    p.request.min_dyn_slots = 2;
    p.request.kl_penalty_us = 18000;
    for (unsigned i = 0; i < layers; ++i) {
        Sensitivity sensitivity{0.4 + 0.1 * (i % 9), 0.25 + 0.16 * (i % 13), 0.3 + 0.05 * (i % 8)};
        p.model.layers.push_back({128 * MiB, 2048, 64, 20 * MiB, 2, sensitivity});
    }
    return p;
}

} // namespace

int main() {
    using namespace mem_plan;
    using Clock = std::chrono::steady_clock;
    std::cout << std::fixed << std::setprecision(3);
    for (auto layers : {40u, 64u}) {
        auto problem = topology(layers);
        Solver solver;
        for (auto gib : {16u, 24u, 32u, 48u, 96u}) {
            problem.hardware.vram_total = gib * GiB;
            const Plan& warm = solver.solve(problem);
            if (!warm.feasible()) throw std::logic_error("benchmark workload is infeasible");
            const double expected = warm.objective_us;
            std::array<double, 5> samples{};
            for (auto& ms : samples) {
                const auto start = Clock::now();
                const Plan& plan = solver.solve(problem);
                ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                if (plan.objective_us != expected) throw std::logic_error("nondeterministic solve");
            }
            std::sort(samples.begin(), samples.end());
            const double median = samples[samples.size() / 2];
            std::cout << "# " << layers << " layers, " << gib << " GiB, " << median
                      << " solve ms, " << 1000.0 / median << " solves/s\n\n"
                      << to_markdown(warm) << '\n' << std::flush;
        }
    }
}
