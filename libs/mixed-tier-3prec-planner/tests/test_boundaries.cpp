#include "support.hpp"

#include <limits>

int main() {
    auto p = fixture();
    auto plan = example_plan();
    auto invalid = [&](Plan bad) {
        throws<std::invalid_argument>([&] { evaluate(p, bad); });
    };
    plan.assignments[0].tier = static_cast<Tier>(255);
    invalid(plan);
    plan = example_plan();
    plan.assignments[0].precision = static_cast<Precision>(3);
    invalid(plan);
    plan.assignments.clear();
    invalid(plan);
    plan = example_plan();
    --p.host_budget;
    throws<std::domain_error>([&] { evaluate(p, plan); });
    p = fixture();
    ++p.min_dyn_slots;
    throws<std::domain_error>([&] { evaluate(p, plan); });

    auto infeasible = [](const Problem& impossible) {
        throws<std::domain_error>([&] { solve_uniform(impossible); });
        throws<std::domain_error>([&] { solve_greedy(impossible); });
        throws<std::domain_error>([&] { solve_exact(impossible); });
    };
    p = fixture();
    p.layers = {{1, {1, 9}}};
    p.fast_budget = 7;
    p.host_budget = 3;
    infeasible(p); // Four bytes free in aggregate, split 1 + 3.
    p.fast_budget = 9;
    check_budgets(p, solve_exact(p));
    throws<std::domain_error>([&] { solve_exact(p, 1, 4); });
    throws<std::invalid_argument>([&] { solve_exact(p, 1, 0); });
    p.fast_budget = 10;
    p.host_budget = 4;
    const auto quantized = solve_exact(p, 1, 4);
    CHECK(quantized.assignments[0].precision == P_mid);
    CHECK(quantized.assignments[1].precision == P_mid);
    CHECK(quantized.assignments[1].tier == FastTier);
    check_budgets(p, quantized);

    const auto max = std::numeric_limits<Bytes>::max();
    p.fast_budget = p.host_budget = max;
    p.min_dyn_slots = max;
    infeasible(p);
    p.precisions = {{{max, 0}, {max, 0.1}, {max, 1}}};
    p.min_dyn_slots = 0;
    for (auto solution : {solve_uniform(p), solve_greedy(p), solve_exact(p), solve_exact(p, 1, max)}) {
        check_budgets(p, solution);
        const auto result = evaluate(p, solution);
        CHECK(result.fast_tier_bytes == max && result.host_tier_bytes == max);
        near(result.fast_hit_rate, 0.9);
        near(result.distortion, 0);
    }
    plan = {{{P_high, FastTier}, {P_high, FastTier}}};
    throws<std::domain_error>([&] { evaluate(p, plan); });
    p.min_dyn_slots = 1;
    infeasible(p);
    p.layers = {{1, {1}}};
    const auto host_only = evaluate(p, solve_exact(p));
    CHECK(host_only.fast_tier_bytes == max && host_only.reserve_bytes == max);
    near(host_only.latency, 1);
    p.layers.push_back({1, {1}});
    infeasible(p);
}
