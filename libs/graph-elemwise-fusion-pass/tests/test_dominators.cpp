#include "check.hpp"

#include <array>
#include <bit>

int main() {
    using namespace gef;
    constexpr Id n = 6;
    constexpr Id pairs = n * (n - 1) / 2;
    Planner planner(n, pairs);
    const std::array<Node, n> nodes{};
    std::vector<Edge> edges;
    for (Id mask = 0; mask < (1u << pairs); ++mask) {
        edges.clear();
        Id bit = 1;
        for (Id u = 0; u < n; ++u) {
            for (Id v = u + 1; v < n; ++v, bit <<= 1)
                if (mask & bit) edges.push_back({u, v});
        }
        const Plan plan = planner.plan(nodes, edges);
        test::verify(plan, nodes, edges);

        // Independently intersect full dominator sets for both directions.
        for (bool reverse : {false, true}) {
            std::array<Id, n> sets{};
            for (Id i = 0; i < n; ++i) {
                const Id v = reverse ? n - 1 - i : i;
                Id common = none;
                for (auto [a, b] : edges)
                    if ((reverse ? a : b) == v) common &= sets[reverse ? b : a];
                if (common == none) common = 0;
                sets[v] = common | (1u << v);
                Id expected = none;
                if (common) {
                    expected = reverse ? static_cast<Id>(std::countr_zero(common))
                                       : static_cast<Id>(std::bit_width(common) - 1);
                }
                CHECK((reverse ? plan.ipdom[v] : plan.idom[v]) == expected);
            }
        }
    }
    return 0;
}
