#include "gpcut/partition.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace test {
using gpcut::Cost;
using gpcut::Edge;
using gpcut::Graph;
using gpcut::Index;
using gpcut::Status;
using gpcut::Workspace;

void tradeoff() {
    Workspace workspace(3, 2);
    const Cost costs[]{1, 10, 12, 2, 3, 13};
    const Edge edges[]{{0, 1, 2}, {1, 2, 3}};
    std::array<Index, 3> placement{};
    std::array<Cost, 2> load{};
    Graph graph{2, costs, edges};
    auto result = workspace.partition(graph, placement, load);
    CHECK(result && result.total_cost == 11 && result.compute_cost == 6);
    CHECK(result.transfer_bytes == 5 && result.transfer_cost == 5 && result.cut_edges == 2);
    CHECK(placement == std::array<Index, 3>{0, 1, 0});
    CHECK(load == std::array<Cost, 2>{4, 2});

    graph.cost_per_byte = 2; // A tie with the split. Prefer device zero.
    result = workspace.partition(graph, placement, load);
    CHECK(result && result.total_cost == 16 && result.cut_edges == 0);
    CHECK(placement == std::array<Index, 3>{0, 0, 0});
    CHECK(load == std::array<Cost, 2>{16, 0});

    graph.cost_per_byte = 0;
    result = workspace.partition(graph, placement, load);
    CHECK(result && result.total_cost == 6 && result.transfer_bytes == 5);
    CHECK(result.transfer_cost == 0 && result.cut_edges == 2);

    // Neither endpoint benefits from switching alone. A joint move to
    // device 2 saves six cost units over the two cheapest unary choices.
    const Cost joint[]{0, 20, 2, 20, 0, 2};
    const Edge link[]{{0, 1, 10}};
    Index moved[2]{};
    Cost three_loads[3]{};
    result = workspace.partition({3, joint, link}, moved, three_loads);
    CHECK(result && result.total_cost == 4 && result.transfer_bytes == 0);
    CHECK(moved[0] == 2 && moved[1] == 2 && three_loads[2] == 4);
}

void pins() {
    Workspace workspace(4, 4);
    const Cost costs[]{1, 2, 9, 1, 8, 3, 4, 1, 8, 7, 4, 1};
    const Edge edges[]{{0, 1, 10}, {1, 2, 1}, {2, 3, 19}, {0, 3, 2}};
    const Index pins[]{2, gpcut::unpinned, gpcut::unpinned, 0};
    std::array<Index, 4> placement{};
    std::array<Cost, 3> load{};
    const auto result = workspace.partition({3, costs, edges, 1, pins}, placement, load);
    CHECK(result && result.total_cost == 26 && result.transfer_bytes == 3);
    CHECK(placement == std::array<Index, 4>{2, 2, 0, 0});
    CHECK(load == std::array<Cost, 3>{11, 0, 12});
}

void topology() {
    Workspace workspace(4, 3);
    Cost load[]{8, 9};
    CHECK(workspace.partition({2, {}, {}}, {}, load));
    CHECK(load[0] == 0 && load[1] == 0);

    const Cost costs[]{0, 15, 4, 4, 20, 0, 2, 1};
    Edge edges[]{{2, 0, 2}, {2, 0, 3}, {2, 0, 0}};
    Index out[4]{};
    Graph graph{2, costs, edges};
    auto result = workspace.partition(graph, out, load);
    CHECK(result && result.cut_edges == 3 && result.transfer_bytes == 5);
    CHECK(out[0] == 0 && out[1] == 0 && out[2] == 1 && out[3] == 1);
    edges[2] = {0, 2, 0};
    CHECK(workspace.partition(graph, out, load).status == Status::cycle);
    edges[2] = {3, 3, 0};
    CHECK(workspace.partition(graph, out, load).status == Status::cycle);
    edges[2] = {0, 1, 8};
    const Cost single[]{9, 4, 8, 2};
    result = workspace.partition({1, single, edges}, out, std::span{load}.first(1));
    CHECK(result && result.total_cost == 23 && load[0] == 23 && result.cut_edges == 0);
}

void validation() {
    Workspace workspace(2, 1);
    const Cost costs[]{3, 0, 2, 1};
    const Index bad_pin[]{0, 2};
    const Edge edges[]{{1, 0, 1}, {1, 0, 2}};
    const Edge bad_edge[]{{0, 2, 7}};
    std::array<Index, 2> out{5, 6};
    std::array<Cost, 2> load{7, 8};
    const Graph graph{2, costs, {}};
    CHECK(workspace.partition({0, costs, {}}, out, load).status == Status::invalid_shape);
    CHECK(workspace.partition({3, costs, {}}, out, load).status == Status::invalid_shape);
    CHECK(workspace.partition(graph, {}, load).status == Status::invalid_shape);
    CHECK(workspace.partition(graph, out, {}).status == Status::invalid_shape);
    CHECK(workspace.partition({2, costs, {}, 1, std::span{bad_pin}.first(1)}, out, load).status
          == Status::invalid_shape);
    CHECK(workspace.partition({2, costs, {}, 1, bad_pin}, out, load).status == Status::invalid_device);
    CHECK(workspace.partition({2, costs, bad_edge}, out, load).status == Status::invalid_edge);
    CHECK(workspace.partition({2, costs, edges}, out, load).status == Status::insufficient_workspace);
    CHECK(Workspace(1, 2).partition(graph, out, load).status == Status::insufficient_workspace);
    CHECK(out == std::array<Index, 2>{5, 6} && load == std::array<Cost, 2>{7, 8});
    for (const Index nodes : {Index{0}, gpcut::unpinned}) {
        bool rejected = false;
        try {
            Workspace oversized(nodes, gpcut::unpinned);
        } catch (const std::length_error&) {
            rejected = true;
        }
        CHECK(rejected);
    }
}

void boundaries() {
    constexpr Cost top = (std::numeric_limits<Cost>::max)();
    Workspace workspace(2, 2);
    Cost costs[]{0, top, top, 0};
    Edge edge[]{{0, 1, top}};
    Index out[2]{};
    Cost load[2]{};
    Graph graph{2, costs, edge};
    auto result = workspace.partition(graph, out, load);
    CHECK(result && result.total_cost == top && result.cut_edges == 0);
    --edge[0].bytes;
    result = workspace.partition(graph, out, load);
    CHECK(result && result.total_cost == top - 1 && result.cut_edges == 1);
    CHECK(out[0] == 0 && out[1] == 1);
    graph.cost_per_byte = 2;
    CHECK(workspace.partition(graph, out, load).status == Status::overflow);

    const Index fixed[]{0, 1};
    const Edge parallel[]{{0, 1, top / 2}, {0, 1, 1}};
    CHECK(workspace.partition({2, costs, parallel, 2, fixed}, out, load).status == Status::overflow);
    const Edge huge[]{{0, 1, top}, {0, 1, 1}};
    CHECK(workspace.partition({2, costs, huge, 0, fixed}, out, load).status == Status::overflow);
    costs[0] = 2;
    CHECK(workspace.partition({2, costs, edge, 1, fixed}, out, load).status == Status::overflow);
    costs[3] = top;
    CHECK(workspace.partition({2, costs, {}, 0, fixed}, out, load).status == Status::overflow);
    CHECK(out[0] == 0 && out[1] == 1 && load[0] == 0 && load[1] == 0);
}

void deep() {
    constexpr Index n = 100000;
    Workspace workspace(n, n - 1);
    std::vector<Cost> costs(2 * n);
    costs[0] = 1;
    costs.back() = 1;
    std::vector<Edge> edges;
    edges.reserve(n - 1);
    for (Index i = 1; i < n; ++i) {
        edges.push_back({i - 1, i, 1});
    }
    std::vector<Index> out(n);
    Cost load[2]{};
    const auto result = workspace.partition({2, costs, edges}, out, load);
    CHECK(result && result.total_cost == 1 && result.cut_edges == 0);
    CHECK(std::all_of(out.begin(), out.end(), [](Index d) { return d == 0; }));
}
} // namespace test

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name = argv[1];
    if (name == "tradeoff") test::tradeoff();
    else if (name == "pins") test::pins();
    else if (name == "topology") test::topology();
    else if (name == "validation") test::validation();
    else if (name == "boundaries") test::boundaries();
    else if (name == "deep") test::deep();
    else CHECK(false);
    return 0;
}
