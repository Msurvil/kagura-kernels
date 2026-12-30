#include "graph_export/exporter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace ge = graph_export;

namespace {

constexpr unsigned seed = 1729;
constexpr std::size_t node_count = 10'000;
constexpr std::size_t warmups = 5;
constexpr std::size_t iterations = 51;

bool benchmark(ge::GraphView graph, ge::Format format) {
    using Clock = std::chrono::steady_clock;
    const auto size = ge::measure(graph, format);
    if (!size) return false;
    std::vector<char> output(size.bytes);
    std::array<double, iterations> seconds{};

    for (std::size_t pass = 0; pass < warmups + iterations; ++pass) {
        const auto start = Clock::now();
        const auto result = ge::serialize(graph, format, output);
        const auto end = Clock::now();
        if (!result || result.bytes != output.size() || output.back() != '\n') return false;
        if (pass >= warmups) {
            seconds[pass - warmups] = std::chrono::duration<double>(end - start).count();
        }
    }
    std::sort(seconds.begin(), seconds.end());
    const double median = seconds[iterations / 2];
    if (median <= 0) return false;
    std::printf("%-4s  %zu bytes/graph  median %.3f ms/graph  %.0f nodes/s  %.2f MiB/s\n",
                format == ge::Format::json ? "JSON" : "DOT", size.bytes, median * 1000,
                static_cast<double>(graph.nodes.size()) / median,
                static_cast<double>(size.bytes) / (1024 * 1024) / median);
    return true;
}

} // namespace

int main() {
    constexpr std::array ops{"Add", "MatMul", "Relu", "Conv", "Reshape", "Reduce"};
    std::mt19937 random(seed);
    std::vector<std::string> names(node_count);
    std::vector<ge::Node> nodes(node_count);
    std::vector<ge::Edge> edges;
    edges.reserve(2 * node_count - 3);
    std::uint64_t offset = 0;
    for (std::size_t i = 0; i < node_count; ++i) {
        names[i] = "layer_" + std::to_string(i);
        const auto op = ops[random() % ops.size()];
        const auto output = 64 * (1 + random() % 1024);
        nodes[i] = {names[i], op, output, 64 * (random() % 256), offset,
                    static_cast<std::uint32_t>(i / 4)};
        offset += output;
        if (i != 0) edges.push_back({i - 1, i});
        if (i > 1) edges.push_back({random() % (i - 1), i, 0, 1});
    }

    const ge::GraphView graph{"inference", nodes, edges};
    std::printf("seed=%u nodes=%zu edges=%zu warmups=%zu samples=%zu\n",
                seed, nodes.size(), edges.size(), warmups, iterations);
    if (!benchmark(graph, ge::Format::dot) || !benchmark(graph, ge::Format::json)) {
        std::fprintf(stderr, "Serialization or timing failed\n");
        return 1;
    }
    return 0;
}
