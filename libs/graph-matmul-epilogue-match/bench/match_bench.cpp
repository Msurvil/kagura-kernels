#include "graph_matmul_epilogue/matcher.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>

namespace {

std::uint32_t next_value(std::uint32_t& state) {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

graph_matmul_epilogue::Graph make_graph(std::size_t target_nodes) {
    using namespace graph_matmul_epilogue;
    Graph graph(target_nodes);
    const auto lhs = graph.add_input();
    const auto rhs = graph.add_input();
    const auto bias_value = graph.add_input();
    const auto residual_value = graph.add_input();
    std::uint32_t state = 0xC0FFEE42U;
    NodeId current = graph.add_matmul(lhs, rhs);
    while (graph.size() < target_nodes) {
        const std::size_t remaining = target_nodes - graph.size();
        const auto choice = next_value(state) % 6U;
        if (remaining == 1U || choice == 0U) {
            current = graph.add_input();
        } else if (choice == 1U) {
            current = graph.add_matmul(current, rhs);
        } else if (choice == 2U) {
            current = graph.add_bias_add(current, bias_value);
        } else if (choice == 3U) {
            current = graph.add_activation(current, ActivationKind::Relu);
        } else if (choice == 4U) {
            current = graph.add_residual_add(current, residual_value);
        } else {
            current = graph.add_cast(current, DataType::F16);
        }
    }
    return graph;
}

}  // namespace

int main() {
    using namespace graph_matmul_epilogue;
    constexpr std::size_t node_count = 10000;
    constexpr std::size_t iterations = 200;
    constexpr std::uint32_t seed = 0xC0FFEE42U;
    const Graph graph = make_graph(node_count);
    PatternMatcher matcher;
    Match match{};
    std::size_t matches = 0;
    const auto started = std::chrono::steady_clock::now();
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        for (NodeId id = 0; id < graph.size(); ++id) {
            if (matcher.try_match(graph, id, match)) {
                ++matches;
            }
        }
    }
    const auto finished = std::chrono::steady_clock::now();
    const double elapsed_seconds = std::chrono::duration<double>(finished - started).count();
    const double tested_nodes = static_cast<double>(graph.size()) * static_cast<double>(iterations);
    const double nodes_per_second = tested_nodes / elapsed_seconds;
    const double nanoseconds_per_node = elapsed_seconds * 1.0e9 / tested_nodes;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "seed=" << seed << '\n';
    std::cout << "nodes=" << graph.size() << " iterations=" << iterations << '\n';
    std::cout << "matches=" << matches << '\n';
    std::cout << "elapsed_ms=" << elapsed_seconds * 1000.0 << '\n';
    std::cout << "throughput_nodes_per_second=" << nodes_per_second << '\n';
    std::cout << "latency_nanoseconds_per_node=" << nanoseconds_per_node << '\n';
    return 0;
}
