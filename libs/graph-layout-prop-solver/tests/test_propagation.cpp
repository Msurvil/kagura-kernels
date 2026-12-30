#include "check.hpp"

int main() {
    const glp::Plan empty({}, {});
    glp::Workspace zero(empty);
    CHECK(empty.solve({}, zero) == glp::Cost{});
    CHECK(empty.peak_states() == 1 && empty.trace_entries() == 0);

    const std::array nodes{A::all, A::column | A::blocked, A::all, A::blocked,
                           A::column, A::row | A::blocked, A::all};
    const glp::Edge edges[]{{0, 1, 4}, {1, 2, 8}, {2, 3, 16}, {4, 5, 32}};
    const glp::Plan plan(nodes, edges);
    glp::Workspace work(plan);
    std::array<L, nodes.size()> out{};
    CHECK(plan.node_count() == nodes.size());
    CHECK(plan.solve(out, work) == glp::Cost{1, 32});
    CHECK(out == std::array{L::blocked, L::blocked, L::blocked, L::blocked,
                            L::column, L::row, L::row});
    const auto by_bytes = plan.solve(out, work, O::bytes);
    CHECK(by_bytes == ::test::score(out, edges));
    return 0;
}
