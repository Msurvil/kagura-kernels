#include "check.hpp"

int main() {
    using namespace gef;
    Planner planner(5, 5);
    const Node nodes[]{test::op, test::op, test::input, test::op, test::op};
    const Edge edges[]{{1, 0}, {4, 0}, {2, 3}, {3, 4}, {3, 1}};
    Options options{64, true, false};
    auto p = planner.plan(nodes, edges, options);
    test::verify(p, nodes, edges, options);
    CHECK(test::matches(p.members(1), {3, 1, 4, 0}));
    CHECK(p.vertical_merges == 3);
    CHECK(p.idom[0] == 3 && p.ipdom[3] == 0);

    options.max_group_size = 2;
    p = planner.plan(nodes, edges, options);
    test::verify(p, nodes, edges, options);
    CHECK(test::matches(p.members(1), {3, 1}));
    CHECK(test::matches(p.members(2), {4, 0}));

    // Producer 0 has another exit. Producer 1 is postdominated by the join.
    const Node fork[]{test::op, test::op, test::barrier, test::op};
    const Edge join[]{{0, 2}, {0, 3}, {1, 3}};
    p = planner.plan(fork, join);
    test::verify(p, fork, join);
    CHECK(p.ipdom[0] == none && p.ipdom[1] == 3 && p.idom[3] == none);
    CHECK(p.group_of[3] == p.group_of[1]);
    return 0;
}
