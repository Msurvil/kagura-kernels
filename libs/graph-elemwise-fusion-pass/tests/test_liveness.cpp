#include "check.hpp"

int main() {
    using namespace gef;
    Planner planner(7, 6);
    const Node nodes[]{test::input, test::op, {Kind::elementwise, 0, true},
                       test::op, test::op, test::barrier, {Kind::elementwise, 1}};
    const Edge edges[]{{0, 1}, {1, 2}, {2, 3}, {3, 4}, {3, 5}, {3, 6}};
    const auto plan = planner.plan(nodes, edges);
    test::verify(plan, nodes, edges);
    CHECK(test::matches(plan.group_of, {0, 1, 1, 1, 1, 2, 3}));
    CHECK(test::matches(plan.last_use, {1, none, 4, 3, 4, 4, 4}));
    CHECK(plan.members(plan.group_count()).empty());
    CHECK(plan.members(none).empty());
    return 0;
}
