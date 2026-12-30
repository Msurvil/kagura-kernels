#include "check.hpp"

#include <stdexcept>

int main() {
    using namespace gef;
    Planner empty(0, 0);
    const auto p = empty.plan({}, {});
    test::verify(p, {}, {});
    CHECK(test::matches(p.offsets, {0}));
    for (bool large_nodes : {false, true}) {
        bool caught = false;
        try {
            Planner invalid(large_nodes ? none : 0, large_nodes ? 0 : none);
        } catch (const std::length_error&) {
            caught = true;
        }
        CHECK(caught);
    }

    Planner planner(3, 3);
    const Node nodes[]{test::input, test::op, test::op};
    const Edge edges[]{{0, 1}, {0, 1}, {1, 2}};
    CHECK(empty.plan(nodes, {}).status == Status::capacity_exceeded);
    CHECK(empty.plan({}, edges).status == Status::capacity_exceeded);
    CHECK(planner.plan(nodes, edges, {0}).status == Status::invalid_options);
    const Node invalid[]{{static_cast<Kind>(255)}};
    CHECK(planner.plan(invalid, {}).status == Status::invalid_node);
    for (const Edge edge : {Edge{1, 0}, Edge{3, 1}, Edge{0, none}}) {
        auto result = planner.plan(nodes, {&edge, 1});
        CHECK(result.status == Status::invalid_edge && result.order.empty());
    }
    const Edge cycle[]{{0, 1}, {1, 2}, {2, 1}};
    const Edge self[]{{2, 2}};
    CHECK(planner.plan(nodes, cycle).status == Status::cycle);
    CHECK(planner.plan(nodes, self).status == Status::cycle);
    const auto valid = planner.plan(nodes, edges);
    test::verify(valid, nodes, edges);
    CHECK(valid.group_count() == 2 && valid.idom[1] == 0);
    CHECK(planner.plan(nodes, edges, {1}).group_count() == 3);
    CHECK(planner.plan(nodes, edges, {none, false, false}).group_count() == 3);
    CHECK(planner.plan({}, {}).group_count() == 0);
    return 0;
}
