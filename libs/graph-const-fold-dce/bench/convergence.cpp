#include "gcfd/optimize.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>

namespace {
using namespace gcfd;
using Clock = std::chrono::steady_clock;
constexpr unsigned seed = 20261229;
constexpr int trials = 31;

Graph synthesize(std::size_t blocks) {
    std::mt19937 rng(seed);
    Graph g;
    g.nodes.reserve(16 * blocks);
    Id previous = none;
    for (std::size_t i = 0; i < blocks; ++i) {
        const auto width = static_cast<std::int64_t>(rng() % 64 + 1);
        const auto batch = rng() % 4 == 0 ? dynamic_dim : 4;
        const Id data = g.add(Node::tensor({3, {batch, width, 8}}));
        const Id shape = g.add({Op::shape_of, data});
        const Id count = g.add({Op::numel, shape});
        const Id axis = g.add(Node::i64(-2));
        const Id dim = g.add({Op::dim, shape, axis});
        const Id offset = g.add({Op::add, dim, count});
        const Id flag = g.add(Node::i64(rng() % 2));
        const Id input = g.add({Op::input_i64});
        const Id shifted = g.add({Op::add, input, offset});
        const Id chosen = g.add({Op::select, flag, shifted, input});
        const Id base = previous == none || rng() % 5 == 0 ? dim : previous;
        const Id next = g.add({Op::add, chosen, base});
        const Id scale = g.add({Op::sub, dim, flag});
        const Id scaled = g.add({Op::mul, scale, input});
        previous = g.add({Op::select, input, scaled, next});
        const Id unused = g.add({Op::mul, dim, dim});
        g.add({Op::add, unused, shifted});
        if (rng() % 4 == 0) g.outputs.push_back(previous);
    }
    g.outputs.push_back(previous);
    return g;
}

struct Counts {
    std::size_t passes{}, folded{}, bypassed{}, removed{};
    bool operator==(const Counts&) const = default;
};

Counts converge(Graph& graph, std::span<Scratch> scratch) {
    Counts counts;
    for (;;) {
        const auto result = gcfd::optimize(graph, scratch);
        if (result.error != Error::ok || ++counts.passes > 3)
            throw std::runtime_error("invalid graph or failed convergence");
        counts.folded += result.folded;
        counts.bypassed += result.bypassed;
        counts.removed += result.removed;
        if (!result.changed()) return counts;
    }
}

void measure(std::size_t blocks) {
    const Graph source = synthesize(blocks);
    const auto nodes = source.nodes.size();
    std::vector<Scratch> scratch(nodes);
    Graph graph = source;
    const auto expected = converge(graph, scratch);
    std::vector<double> samples;
    for (int run = -2; run < trials; ++run) {
        graph = source;
        const auto start = Clock::now();
        const auto stats = converge(graph, scratch);
        const auto elapsed = Clock::now() - start;
        if (stats != expected) throw std::runtime_error("inconsistent pass counts");
        if (run >= 0) samples.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
    }
    std::sort(samples.begin(), samples.end());
    const double median = samples[trials / 2];
    std::cout << nodes << ' ' << graph.nodes.size() << ' ' << expected.passes << ' '
              << expected.folded << ' ' << expected.bypassed << ' ' << expected.removed << ' '
              << std::fixed << std::setprecision(2) << median << ' ' << samples[trials * 95 / 100]
              << ' ' << static_cast<double>(nodes) / median << '\n';
}
} // namespace

int main() {
    std::cout << "seed=" << seed << " warmups=3 trials=" << trials << " (includes stable pass)\n"
              << "nodes live passes folded bypassed removed median_us p95_us Mnodes/s\n";
    for (std::size_t blocks : {128, 2048, 16384}) measure(blocks);
    return 0;
}
