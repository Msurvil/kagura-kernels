#include "check.hpp"

int main() {
    // Matching the heavy producer requires two conversions into the join.
    const std::array nodes{A::column, A::row, A::row, A::all};
    const glp::Edge edges[]{{0, 3, 100}, {1, 3, 2}, {2, 3, 3}};
    const glp::Plan plan(nodes, edges);
    glp::Workspace work(plan);
    std::array<L, nodes.size()> out{};
    CHECK(plan.solve(out, work) == glp::Cost{1, 100});
    CHECK(out[3] == L::row);
    CHECK(plan.solve(out, work, O::bytes) == glp::Cost{2, 5});
    CHECK(out[3] == L::column);

    // Equal bytes favor fewer edges, including zero-byte and parallel edges.
    const glp::Edge equal_bytes[]{{0, 3, 12}, {1, 3, 0}, {1, 3, 12}};
    const glp::Plan byte_tie(nodes, equal_bytes);
    CHECK(byte_tie.solve(out, work, O::bytes) == glp::Cost{1, 12});
    CHECK(out[3] == L::row);

    // Equal counts favor the lower byte cost.
    const glp::Edge equal_counts[]{{0, 3, 9}, {2, 3, 0}};
    const glp::Plan count_tie(nodes, equal_counts);
    CHECK(count_tie.solve(out, work) == glp::Cost{1, 0});
    CHECK(out[3] == L::column);
    return 0;
}
