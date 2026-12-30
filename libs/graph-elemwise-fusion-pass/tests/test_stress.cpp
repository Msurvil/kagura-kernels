#include "check.hpp"

int main() {
    using namespace gef;
    constexpr Id n = 50000;
    Planner planner(n, n - 1);
    std::vector<Node> nodes(n);
    std::vector<Edge> edges(n - 1);
    for (Id i = 1; i < n; ++i) edges[i - 1] = {i, i - 1};
    const Options unlimited{none};
    auto p = planner.plan(nodes, edges, unlimited);
    test::verify(p, nodes, edges, unlimited);
    CHECK(p.group_count() == 1 && p.vertical_merges == n - 1);
    CHECK(p.last_use[0] == 1 && p.last_use[n - 1] == none);
    CHECK(p.idom[0] == 1 && p.ipdom[n - 1] == n - 2);

    nodes.resize(2049);
    nodes[0] = test::input;
    edges.resize(2048);
    for (Id i = 1; i < nodes.size(); ++i) edges[i - 1] = {0, i};
    p = planner.plan(nodes, edges);
    test::verify(p, nodes, edges);
    CHECK(p.group_count() == 33 && p.horizontal_merges == 2016);

    // Alternating domains prevent vertical fusion. Although each vertex has
    // a shortcut from the root, every sibling pair is ordered by the chain.
    nodes.resize(513);
    edges.resize(512);
    for (Id i = 2; i < nodes.size(); ++i) {
        nodes[i].domain = (i + 1) % 2;
        edges.push_back({i - 1, i});
    }
    p = planner.plan(nodes, edges);
    test::verify(p, nodes, edges);
    CHECK(p.group_count() == nodes.size());
    return 0;
}
