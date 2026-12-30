#include "gpcut/partition.hpp"
#include "check.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace test {
using gpcut::Cost;
using gpcut::Edge;
using gpcut::Graph;
using gpcut::Index;
using Labels = std::vector<Index>;

Cost objective(Graph graph, const Labels& labels) {
    Cost value = 0;
    for (Index v = 0; v < labels.size(); ++v) {
        value += graph.compute[v * graph.devices + labels[v]];
    }
    for (const Edge& e : graph.edges) {
        if (labels[e.from] != labels[e.to]) {
            value += graph.cost_per_byte * e.bytes;
        }
    }
    return value;
}

// Try every subset of free vertices, including the empty move. The first
// optimal mask in numeric order gives the inclusion-minimal set of switches.
bool exhaustive_move(Graph graph, Labels& labels, Index target) {
    Labels trial = labels;
    Labels best = labels;
    Cost minimum = test::objective(graph, labels);
    for (Index mask = 1; mask < (Index{1} << labels.size()); ++mask) {
        for (Index i = 0; i < labels.size(); ++i) {
            const bool change = ((mask >> i) & 1) && graph.pins[i] == gpcut::unpinned;
            trial[i] = change ? target : labels[i];
        }
        const Cost value = test::objective(graph, trial);
        if (value < minimum) {
            minimum = value;
            best = trial;
        }
    }
    if (best == labels) return false;
    labels = best;
    return true;
}

Labels reference(Graph graph) {
    Labels labels(graph.pins.begin(), graph.pins.end());
    for (Index v = 0; v < labels.size(); ++v) {
        if (labels[v] != gpcut::unpinned) continue;
        labels[v] = 0;
        if (graph.devices > 2) {
            const auto row = graph.compute.subspan(v * graph.devices, graph.devices);
            labels[v] = static_cast<Index>(std::min_element(row.begin(), row.end()) - row.begin());
        }
    }
    if (graph.devices == 2) {
        test::exhaustive_move(graph, labels, 1);
    } else {
        bool improved;
        do {
            improved = false;
            for (Index d = 0; d < graph.devices; ++d) {
                if (test::exhaustive_move(graph, labels, d)) improved = true;
            }
        } while (improved);
    }
    return labels;
}

void verify(bool binary) {
    std::mt19937 rng(61873);
    gpcut::Workspace workspace(8, 56);
    for (int round = 0; round < 500; ++round) {
        const Index n = 1 + rng() % 8;
        const Index k = binary ? 2 : 3 + rng() % 3;
        std::vector<Cost> costs(n * k);
        for (Cost& cost : costs) cost = rng() % 25;
        Labels pins(n, gpcut::unpinned);
        for (Index& d : pins) {
            if (rng() % 5 == 0) d = rng() % k;
        }
        Labels order(n);
        std::iota(order.begin(), order.end(), Index{0});
        for (Index i = n; i > 1; --i) std::swap(order[i - 1], order[rng() % i]);
        std::vector<Edge> edges;
        for (Index i = 0; i < n; ++i) {
            for (Index j = i + 1; j < n; ++j) {
                if (rng() % 2) edges.push_back({order[i], order[j], rng() % 12});
                if (rng() % 8 == 0) edges.push_back({order[i], order[j], rng() % 6});
            }
        }
        const Graph graph{k, costs, edges, rng() % 5, pins};
        const Labels expected = test::reference(graph);
        Labels actual(n);
        std::vector<Cost> load(k);
        std::vector<Cost> expected_load(k);
        for (Index v = 0; v < n; ++v) {
            expected_load[expected[v]] += costs[v * k + expected[v]];
        }
        Cost bytes = 0;
        Index crossings = 0;
        for (const Edge& edge : edges) {
            if (expected[edge.from] != expected[edge.to]) {
                bytes += edge.bytes;
                ++crossings;
            }
        }
        for (int run = 0; run < 2; ++run) {
            const auto result = workspace.partition(graph, actual, load);
            CHECK(result && result.total_cost == test::objective(graph, expected));
            CHECK(actual == expected && load == expected_load);
            CHECK(result.transfer_bytes == bytes && result.cut_edges == crossings);
            CHECK(result.transfer_cost == bytes * graph.cost_per_byte);
            CHECK(result.compute_cost == std::accumulate(load.begin(), load.end(), Cost{0}));
            std::reverse(edges.begin(), edges.end());
        }
    }
}
} // namespace test

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name = argv[1];
    CHECK(name == "binary" || name == "expansion");
    test::verify(name == "binary");
    return 0;
}
