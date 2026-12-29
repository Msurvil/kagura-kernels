#include "support.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <tuple>

namespace {

// Enumerate all six choices per expert in raw bytes. No solver internals,
// bound, state merging or plan evaluator enter the reference objective.
struct Reference {
    struct Item { double probability, sensitivity; };
    const Problem& problem;
    Bytes quantum;
    double lambda;
    std::vector<Item> items;
    std::tuple<double, double, double> optimum{1e100, 0, 0};

    void visit(std::size_t i, Bytes fast, Bytes host, double d, double latency) {
        if (i == items.size()) {
            optimum = std::min(optimum, std::tuple{d + lambda * latency, d, latency});
            return;
        }
        for (const auto& spec : problem.precisions) {
            const auto rounded = quantum * ((spec.bytes + quantum - 1) / quantum);
            const auto cost = d + items[i].sensitivity * spec.distortion * items[i].probability;
            if (rounded <= fast) {
                visit(i + 1, fast - rounded, host, cost, latency);
            }
            if (rounded <= host) {
                visit(i + 1, fast, host - rounded, cost, latency + items[i].probability);
            }
        }
    }

    void compare(bool check_ties = false) {
        for (const auto& layer : problem.layers) {
            const double sum = std::accumulate(layer.frequencies.begin(), layer.frequencies.end(), 0.);
            for (auto f : layer.frequencies) {
                items.push_back({f / sum / problem.layers.size(), layer.sensitivity});
            }
        }
        const auto reserved = problem.layers.size() * problem.min_dyn_slots * problem.precisions[0].bytes;
        visit(0, problem.fast_budget - reserved, problem.host_budget, 0, 0);
        const auto plan = solve_exact(problem, lambda, quantum);
        check_budgets(problem, plan);
        const auto metrics = evaluate(problem, plan);
        near(metrics.objective(lambda), std::get<0>(optimum));
        if (check_ties) {
            near(metrics.distortion, std::get<1>(optimum));
            near(metrics.latency, std::get<2>(optimum));
        }
        Bytes fast = reserved, host = 0;
        for (auto a : plan.assignments) {
            const auto actual = problem.precisions[static_cast<int>(a.precision)].bytes;
            (a.tier == FastTier ? fast : host) += ((actual + quantum - 1) / quantum) * quantum;
        }
        CHECK(fast <= problem.fast_budget && host <= problem.host_budget);
        CHECK(solve_exact(problem, lambda, quantum) == plan);
    }
};

} // namespace

int main() {
    for (auto lambda : {0., 0.125, 0.5, 1., 8.}) {
        Reference{fixture(), 1, lambda}.compare(true);
    }
    std::mt19937_64 rng(6371);
    for (int trial = 0; trial < 360; ++trial) {
        Problem p;
        const Bytes quantum = 1 + rng() % 5;
        const Bytes low = 1 + rng() % 7, mid = low + rng() % 6, high = mid + rng() % 6;
        const double dm = static_cast<double>(rng() % 9) / 8;
        p.precisions = {{{high, 0}, {mid, dm}, {low, 1}}};
        const auto count = 2 + rng() % 5;
        p.layers.resize(1 + rng() % 2);
        for (std::size_t i = 0; i < count; ++i) {
            auto& layer = p.layers[i % p.layers.size()];
            layer.sensitivity = static_cast<double>(rng() % 10) / 4;
            layer.frequencies.push_back(static_cast<double>(rng() % 7 + layer.frequencies.empty()));
        }
        p.min_dyn_slots = rng() % 3;
        const Bytes rounded = quantum * ((low + quantum - 1) / quantum);
        const auto fast_count = rng() % (count + 1);
        p.fast_budget = p.min_dyn_slots * high * p.layers.size() + rounded * fast_count + rng() % 13;
        p.host_budget = (count - fast_count) * rounded + rng() % 13;
        const double lambda = trial % 3 == 0 ? 0. : static_cast<double>(rng() % 100) / 17;
        Reference{p, quantum, lambda}.compare();
        if (quantum == 1) {
            const double optimum = evaluate(p, solve_exact(p, lambda)).objective(lambda);
            CHECK(optimum <= evaluate(p, solve_greedy(p, lambda)).objective(lambda) + 1e-12);
            CHECK(optimum <= evaluate(p, solve_uniform(p, lambda)).objective(lambda) + 1e-12);
        }
    }
}
