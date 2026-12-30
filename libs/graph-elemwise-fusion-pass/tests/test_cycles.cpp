#include "check.hpp"

int main() {
    using namespace gef;
    Planner planner(6, 6);
    const Node nodes[]{test::op, test::barrier, test::op};
    const Edge shortcut[]{{0, 1}, {1, 2}, {0, 2}};
    auto p = planner.plan(nodes, shortcut);
    test::verify(p, nodes, shortcut);
    CHECK(p.group_count() == 3);

    // Horizontal siblings have a path through a barrier.
    const Node fork[]{test::input, test::op, test::barrier, test::op};
    const Edge path[]{{0, 1}, {1, 2}, {2, 3}, {0, 3}};
    p = planner.plan(fork, path);
    test::verify(p, fork, path);
    CHECK(p.idom[3] == 0 && p.group_count() == 4);

    // 2 -> 4 alone is safe, but 2 was already fused with 1, which feeds 3.
    const Node fused[]{test::input, test::op, test::op, test::barrier, test::op};
    const Edge crossing[]{{0, 1}, {0, 2}, {1, 3}, {3, 4}, {2, 4}};
    p = planner.plan(fused, crossing);
    test::verify(p, fused, crossing);
    CHECK(p.group_of[1] == p.group_of[2] && p.group_of[2] != p.group_of[4]);

    // Both 1 and 2 can move in front of 0, so 0 and 3 can fuse.
    const Node movable[]{test::op, test::barrier, test::barrier, test::op};
    const Edge dependencies[]{{0, 3}, {1, 2}, {2, 3}};
    p = planner.plan(movable, dependencies);
    test::verify(p, movable, dependencies);
    CHECK(test::matches(p.order, {1, 2, 0, 3}));
    CHECK(test::matches(p.members(2), {0, 3}));
    return 0;
}
