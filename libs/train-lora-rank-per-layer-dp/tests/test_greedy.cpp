#include "check.hpp"
#include "rank_dp/allocator.hpp"

using namespace rank_dp;

int main() {
    const Module a{"a", 1, 1, {9, 4, 0, 0, 0, 0}};
    const Module b{"b", 2, 1, {5, 0, 0, 0, 0, 0}};
    Allocator solver({a, b});
    Allocation g, u, d;

    // Two consecutive upgrades on A beat B in density but leave only 4
    // parameters. Taking one upgrade on each attains a lower residual.
    solver.uniform({Unit::parameters, 20}, u);
    solver.greedy({Unit::parameters, 20}, g);
    CHECK(g == u);
    CHECK(g.error == 4);
    CHECK(g.ranks == std::vector<Rank>({4, 4}));

    // If the next most efficient upgrade does not fit, keep looking.
    Allocator skip({{"first", 2, 1, {8, 0, 0, 0, 0, 0}},
                    {"second", 2, 1, {6, 0, 0, 0, 0, 0}},
                    {"third", 1, 1, {3, 0, 0, 0, 0, 0}}});
    skip.greedy({Unit::parameters, 20}, g);
    CHECK(g.ranks == std::vector<Rank>({4, 0, 4}));
    CHECK(g.cost.parameters == 20);

    // Indivisible weights can make the density choice suboptimal.
    Allocator gap({{"light", 1, 1, {4, 0, 0, 0, 0, 0}}, b});
    const Budget tight{Unit::parameters, 12};
    gap.uniform(tight, u);
    gap.greedy(tight, g);
    gap.exact(tight, d);
    CHECK(d.error == 4 && g.error == 5 && u.error == 9);
    CHECK(g.ranks == std::vector<Rank>({4, 0}));
    CHECK(d.ranks == std::vector<Rank>({0, 4}));

    Allocator mixed({{"high", 1, 1, {10, 0, 0, 0, 0, 0}, 8},
                     {"low", 1, 1, {5, 0, 0, 0, 0, 0}, 1}});
    mixed.greedy({Unit::parameters, 8}, g);
    CHECK(g.ranks == std::vector<Rank>({4, 0}));
    mixed.greedy({Unit::bytes, 64}, g);
    CHECK(g.ranks == std::vector<Rank>({0, 4}));
    CHECK(g.cost.bytes == 8);
}
