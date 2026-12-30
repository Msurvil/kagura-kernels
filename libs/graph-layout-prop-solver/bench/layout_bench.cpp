#include <glp/solver.hpp>

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using glp::Allowed;
using glp::Layout;
using glp::Objective;

constexpr unsigned seed = 24301;
constexpr std::size_t node_count = 4096;
constexpr int repetitions = 500;

struct Graph {
    std::vector<Allowed> nodes;
    std::vector<glp::Edge> edges;
};

Graph generate() {
    constexpr std::array masks{
        Allowed::row, Allowed::column, Allowed::blocked,
        Allowed::row | Allowed::column, Allowed::column | Allowed::blocked,
        Allowed::row | Allowed::blocked, Allowed::all, Allowed::all, Allowed::all,
        Allowed::all, Allowed::all, Allowed::all};
    std::mt19937 rng(seed);
    Graph graph;
    std::vector<std::uint64_t> sizes(node_count);
    for (std::size_t i = 0; i < node_count; ++i) {
        graph.nodes.push_back(masks[rng() % masks.size()]);
        sizes[i] = 65536ull << (rng() % 7);
        if (i > 0) {
            graph.edges.push_back({i - 1, i, sizes[i - 1]});
        }
        if (i >= 4 && rng() % 3 == 0) {
            const std::size_t from = i - (2 + rng() % 3);
            graph.edges.push_back({from, i, sizes[from]});
        }
    }
    return graph;
}

glp::Cost evaluate(const Graph& graph, std::span<const Layout> layouts) {
    glp::Cost score;
    for (const auto& edge : graph.edges) {
        if (layouts[edge.from] != layouts[edge.to]) {
            ++score.transposes;
            score.bytes += edge.bytes;
        }
    }
    return score;
}

void measure(const Graph& graph, const glp::Plan& plan, glp::Workspace& work,
             std::span<Layout> out, Objective objective, glp::Cost naive) {
    const auto expected = plan.solve(out, work, objective);
    if (expected != evaluate(graph, out)) {
        throw std::runtime_error("layout score mismatch");
    }
    for (int i = 0; i < 10; ++i) {
        (void)plan.solve(out, work, objective);
    }
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < repetitions; ++i) {
        if (plan.solve(out, work, objective) != expected) {
            throw std::runtime_error("inconsistent solve");
        }
    }
    const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    const auto seconds = elapsed / repetitions;
    const double reduction = 100.0 * (1.0 - static_cast<double>(expected.bytes) /
                                               static_cast<double>(naive.bytes));
    std::cout << (objective == Objective::bytes ? "bytes-first" : "edges-first")
              << " transposes=" << expected.transposes << " bytes=" << expected.bytes
              << " byte_reduction=" << reduction << "% us/solve=" << seconds * 1e6
              << " Mnodes/s=" << node_count / seconds / 1e6 << '\n';
}

} // namespace

int main() {
    const auto graph = generate();
    const glp::Plan plan(graph.nodes, graph.edges);
    glp::Workspace work(plan);
    std::vector<Layout> out;
    for (Allowed mask : graph.nodes) {
        const unsigned bits = static_cast<unsigned>(mask);
        out.push_back((bits & 1u) ? Layout::row : (bits & 2u) ? Layout::column : Layout::blocked);
    }
    const auto naive = evaluate(graph, out);
    std::cout << std::fixed << std::setprecision(2)
              << "seed=" << seed << " nodes=" << node_count << " edges=" << graph.edges.size()
              << " peak_states=" << plan.peak_states() << " repetitions=" << repetitions << '\n'
              << "naive transposes=" << naive.transposes << " bytes=" << naive.bytes << '\n';
    measure(graph, plan, work, out, Objective::transposes, naive);
    measure(graph, plan, work, out, Objective::bytes, naive);
    return 0;
}
