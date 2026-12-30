#include "graph_ssa/graph.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

namespace {
namespace ir = graph_ssa;
using Clock = std::chrono::steady_clock;
constexpr std::size_t nodes = 10000;
constexpr std::size_t inputs = 16;
constexpr unsigned seed = 1729;
constexpr int warmups = 5;
constexpr int samples = 101;
using Times = std::array<double, samples>;

struct EdgePair {
    ir::Value lhs, rhs;
    bool multiply;
};

double micros(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

void report(const char* phase, Times times) {
    std::sort(times.begin(), times.end());
    const double median = times[samples / 2];
    std::printf("%-14s %9.2f us median  %9.2f us p95  %7.2f Mnodes/s\n",
                phase, median, times[95], nodes / median);
}
} // namespace

int main() {
    std::mt19937 random(seed);
    std::vector<EdgePair> edges;
    std::vector<bool> used(nodes);
    for (std::size_t i = inputs; i < nodes; ++i) {
        const std::size_t a = random() % i;
        const std::size_t b = random() % i;
        edges.push_back({{a}, {b}, (random() & 1u) != 0});
        used[a] = used[b] = true;
    }
    std::vector<ir::Value> sinks;
    for (std::size_t i = 0; i < nodes; ++i) {
        if (!used[i]) sinks.push_back({i});
    }

    ir::Graph graph;
    ir::Workspace work;
    graph.reserve(nodes, sinks.size());
    work.reserve(nodes);
    Times build{}, sort{}, total{};
    std::span<const ir::Value> order;
    for (int i = -warmups; i < samples; ++i) {
        const auto start = Clock::now();
        graph.clear();
        for (std::size_t j = 0; j < inputs; ++j) graph.input({ir::DType::f32, {8, 64}});
        for (const auto& edge : edges) {
            if (edge.multiply) graph.mul(edge.lhs, edge.rhs);
            else graph.add(edge.lhs, edge.rhs);
        }
        for (auto v : sinks) graph.output(v);
        const auto middle = Clock::now();
        order = work.topological_sort(graph.view());
        const auto end = Clock::now();
        if (i >= 0) {
            build[i] = micros(start, middle);
            sort[i] = micros(middle, end);
            total[i] = micros(start, end);
        }
    }

    ir::verify(graph.view());
    if (order.size() != nodes) return 1;
    std::vector<bool> ready(nodes);
    for (auto v : order) {
        const auto& n = graph.at(v);
        if (ready[v.id] || (n.lhs != ir::Value{} && !ready[n.lhs.id]) ||
            (n.rhs != ir::Value{} && !ready[n.rhs.id])) return 1;
        ready[v.id] = true;
    }
    std::printf("DAG nodes=%zu inputs=%zu edges=%zu outputs=%zu seed=%u warmups=%d samples=%d\n",
                nodes, inputs, edges.size() * 2, sinks.size(), seed, warmups, samples);
    report("build", build);
    report("topo + checks", sort);
    report("build + topo", total);
    return 0;
}
