#include "moe/planner.hpp"
#include "moe/trace.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <utility>

namespace {

constexpr moe::Bytes mib = 1024 * 1024;
constexpr moe::Bytes quantum = 8 * mib;
constexpr double joint_weight = 0.15;
using Clock = std::chrono::steady_clock;

moe::Problem workload() {
    moe::Problem problem;
    problem.precisions = {{{24 * mib, 0.01}, {16 * mib, 0.13}, {8 * mib, 0.65}}};
    problem.fast_budget = 24 * 1024 * mib;
    problem.host_budget = 50 * 1024 * mib;
    problem.min_dyn_slots = 2;
    std::mt19937_64 rng(42);
    for (int l = 0; l < 40; ++l) {
        moe::Layer layer{0.6 + static_cast<double>(rng() % 1001) / 1000, {}};
        for (int e = 0; e < 128; ++e) {
            const double jitter = 0.9 + static_cast<double>(rng() % 201) / 1000;
            layer.frequencies.push_back(jitter / (2 + e));
        }
        problem.layers.push_back(std::move(layer));
    }
    return problem;
}

struct Run {
    moe::Plan plan;
    moe::Metrics metrics;
    double ms;
};

template<class Function>
Run measure(const moe::Problem& problem, Function solve) {
    auto reference = solve();
    std::array<double, 5> times;
    for (auto& time : times) {
        const auto start = Clock::now();
        const auto plan = solve();
        time = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (plan != reference) {
            throw std::logic_error("non-reproducible assignment");
        }
    }
    std::sort(times.begin(), times.end());
    const auto metrics = moe::evaluate(problem, reference);
    return {std::move(reference), metrics, times[times.size() / 2]};
}

void print_metrics(const moe::Metrics& m) {
    std::cout << "  " << m.distortion << "  " << m.fast_hit_rate << "  "
              << m.fast_tier_bytes / mib << "  " << m.host_tier_bytes / mib;
}

Run compare(const moe::Problem& problem, double weight) {
    std::cout << std::fixed << std::setprecision(6)
              << "40 x 128 experts, lambda=" << weight << ", median of 5 solves\n"
              << "solver   ms  experts/s  distortion  hit_rate  fast_MiB  host_MiB  "
                 "objective  reduction_vs_uniform(%)\n";
    const auto uniform = measure(problem, [&] { return moe::solve_uniform(problem, weight); });
    const auto greedy = measure(problem, [&] { return moe::solve_greedy(problem, weight); });
    auto dp = measure(problem, [&] { return moe::solve_exact(problem, weight, quantum); });
    auto report = [&](const char* name, const Run& run) {
        const auto throughput = 1000.0 * static_cast<double>(run.plan.assignments.size()) / run.ms;
        std::cout << name << "  " << run.ms << "  " << std::llround(throughput);
        print_metrics(run.metrics);
        std::cout << "  " << run.metrics.objective(weight) << "  "
                  << 100 * (1 - run.metrics.distortion / uniform.metrics.distortion) << '\n';
    };
    report("uniform", uniform);
    report("greedy ", greedy);
    report("DP     ", dp);
    std::cout << "DP distortion reduction vs greedy (%)  "
              << 100 * (1 - dp.metrics.distortion / greedy.metrics.distortion) << '\n';

    if (dp.metrics.objective(weight) > std::min(uniform.metrics.objective(weight),
                                                 greedy.metrics.objective(weight)) + 1e-12) {
        throw std::logic_error("DP objective exceeds a feasible alternative");
    }
    return dp;
}

} // namespace

int main() {
    const auto problem = workload();
    compare(problem, 0);
    const auto joint = compare(problem, joint_weight);
    const moe::TraceSampler sampler(problem, joint.plan);
    const auto observed = sampler.sample(1000000, 17);
    std::cout << "DP trace (1M draws) distortion  " << observed.distortion
              << "  hit_rate  " << observed.fast_hit_rate << '\n';

    const auto error_d = std::abs(observed.distortion - sampler.predicted().distortion);
    const auto error_h = std::abs(observed.fast_hit_rate - sampler.predicted().fast_hit_rate);
    std::cout << "absolute errors  distortion  " << error_d << "  hit_rate  " << error_h << '\n';
    if (std::max(error_d, error_h) > 0.003) {
        throw std::logic_error("trace outside the benchmark tolerance");
    }

    constexpr std::array weights{0.0, 0.02, 0.05, joint_weight, 0.35, 0.75, 1.5, 4.0};
    std::cout << "DP frontier\nlambda  distortion  hit_rate  fast_MiB  host_MiB\n";
    const auto start = Clock::now();
    const auto frontier = moe::pareto_frontier(problem, weights, moe::Solver::Exact, quantum);
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    for (const auto& point : frontier) {
        std::cout << point.lambda;
        print_metrics(point.metrics);
        std::cout << '\n';
    }
    std::cout << "sweep_ms  " << elapsed << '\n';
}
