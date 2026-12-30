#include "check.hpp"

int main() {
    using namespace gef;
    Planner planner(7, 6);
    const Node other{Kind::elementwise, 7};
    const Node nodes[]{test::input, test::op, other, test::op, other, test::op, test::op};
    const Edge edges[]{{0, 4}, {0, 3}, {0, 1}, {0, 2}};
    auto p = planner.plan(nodes, edges);
    test::verify(p, nodes, edges);
    CHECK(p.horizontal_merges == 2 && p.vertical_merges == 0);
    CHECK(test::matches(p.members(p.group_of[1]), {1, 3}));
    CHECK(test::matches(p.members(p.group_of[2]), {2, 4}));
    CHECK(p.group_of[5] != p.group_of[6]);

    const Options vertical_only{64, true, false};
    p = planner.plan(nodes, edges, vertical_only);
    test::verify(p, nodes, edges, vertical_only);
    CHECK(p.group_count() == 7);

    // The two joins have the same dominator despite having no edge from it.
    const Node joins[]{test::input, test::barrier, test::barrier, test::op, test::op};
    const Edge fan[]{{0, 1}, {0, 2}, {1, 3}, {2, 3}, {1, 4}, {2, 4}};
    const Options horizontal_only{64, false, true};
    p = planner.plan(joins, fan, horizontal_only);
    test::verify(p, joins, fan, horizontal_only);
    CHECK(p.idom[3] == 0 && p.idom[4] == 0);
    CHECK(p.horizontal_merges == 1 && p.group_of[3] == p.group_of[4]);

    // Independent binary operations on the same two external tensors.
    const Node binary[]{test::input, test::input, test::op, test::op};
    const Edge operands[]{{1, 3}, {0, 3}, {1, 2}, {0, 2}, {0, 2}};
    p = planner.plan(binary, operands);
    test::verify(p, binary, operands);
    CHECK(p.idom[2] == none && p.idom[3] == none);
    CHECK(test::matches(p.members(2), {2, 3}));
    CHECK(p.horizontal_merges == 1);
    return 0;
}
