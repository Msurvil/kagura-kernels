#include "support.hpp"

int main() {
    auto p = fixture();
    p.layers = {{1, {1, 4, 2}}};
    p.min_dyn_slots = 0;
    p.fast_budget = 4;
    p.host_budget = 8;
    const auto uniform = solve_uniform(p);
    const Plan mid{{{P_mid, HostTier}, {P_mid, FastTier}, {P_mid, HostTier}}};
    CHECK(uniform == mid);
    const auto quick = solve_uniform(p, 10);
    CHECK(quick.assignments[0].tier == HostTier);
    CHECK(quick.assignments[1].tier == FastTier);
    CHECK(quick.assignments[2].tier == FastTier);
    near(evaluate(p, quick).fast_hit_rate, 6. / 7);
    CHECK(quick.assignments[0].precision == P_low);

    // The two best low-to-mid improvements beat spending four bytes on a
    // single direct upgrade. With the same sizes, a changed penalty flips it.
    p.fast_budget = 0;
    p.host_budget = 10;
    const auto split = solve_greedy(p);
    CHECK(split.assignments[1].precision == P_mid);
    CHECK(split.assignments[2].precision == P_mid);
    CHECK(split.assignments[0].precision == P_low);
    p.precisions[1].distortion = 0.8;
    const auto direct = solve_greedy(p);
    CHECK(direct.assignments[1].precision == P_high);
    CHECK(direct.assignments[2].precision == P_low);

    p = fixture();
    p.layers = {{0.1, {1}}, {10, {1}}};
    p.min_dyn_slots = 0;
    p.fast_budget = 0;
    p.host_budget = 6;
    CHECK(solve_greedy(p).assignments[1].precision == P_mid);
    p.precisions[0].bytes = p.precisions[1].bytes = 2;
    const auto free_upgrades = solve_greedy(p);
    CHECK(free_upgrades.assignments[0].precision == P_high);
    CHECK(free_upgrades.assignments[1].precision == P_high);

    p = fixture();
    p.layers = {{1, {1, 1, 1, 1}}};
    p.fast_budget = 10;
    p.host_budget = 4;
    for (const Plan& plan : {solve_uniform(p), solve_greedy(p)}) {
        check_budgets(p, plan);
        CHECK(plan.assignments[0].tier == FastTier && plan.assignments[1].tier == FastTier);
    }
    CHECK(solve_greedy(p) == solve_greedy(p));

    auto mixed = p;
    mixed.layers = {{1, {1, 2, 3, 4, 5, 6, 7, 8}}};
    mixed.fast_budget = 18;
    mixed.host_budget = 20;
    for (double lambda : {0., 0.1, 1., 20.}) {
        const auto plan = solve_greedy(mixed, lambda);
        check_budgets(mixed, plan);
        bool fast_seen[3]{};
        for (auto a : plan.assignments) {
            auto& seen = fast_seen[static_cast<int>(a.precision)];
            if (a.tier == FastTier) {
                seen = true;
            } else {
                CHECK(!seen);
            }
        }
    }
    p.host_budget = 0;
    p.fast_budget = 30;
    near(evaluate(p, solve_greedy(p)).distortion, 0);
    near(evaluate(p, solve_uniform(p)).fast_hit_rate, 1);
}
