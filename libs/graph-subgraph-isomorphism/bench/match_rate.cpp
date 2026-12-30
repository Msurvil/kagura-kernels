#include <gsi/matcher.hpp>

#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr unsigned seed = 20261229;
constexpr unsigned templates = 50;
constexpr unsigned blocks = 4096;
constexpr unsigned rounds = 1024;

struct Model {
    std::vector<gsi::Node> nodes;
    std::vector<gsi::Edge> edges;
    std::array<gsi::NodeId, 2> previous{UINT32_MAX, UINT32_MAX};

    // Five producer ops x five activations x two dtypes. Connect the blocks
    // of each dtype through their sinks to form two dataflow chains.
    void append(unsigned id, bool swap_operand) {
        const auto lane = id / 25;
        const auto dtype = lane == 0 ? 16u : 32u;
        const auto producer = id % 5;
        const auto activation = id / 5 % 5;
        const auto base = static_cast<gsi::NodeId>(nodes.size());
        if (previous[lane] != UINT32_MAX) {
            edges.push_back({previous[lane], base});
        }
        nodes.insert(nodes.end(), {{producer, dtype}, {5, dtype}, {6 + activation, dtype}});
        edges.push_back({base, base + 1, swap_operand ? 1u : 0u});
        edges.push_back({base + 1, base + 2});
        switch ((producer + activation) % 3) {
        case 1: // Residual addition
            nodes.push_back({11, dtype});
            edges.push_back({base + 2, base + 3});
            edges.push_back({base, base + 3, 1});
            break;
        case 2: // Parallel scale branch and join
            nodes.insert(nodes.end(), {{12, dtype}, {11, dtype}});
            edges.push_back({base + 1, base + 3});
            edges.push_back({base + 2, base + 4});
            edges.push_back({base + 3, base + 4, 1});
            break;
        }
        previous[lane] = static_cast<gsi::NodeId>(nodes.size() - 1);
    }
};

} // namespace

int main() {
    std::mt19937 rng(seed);
    std::vector<gsi::Graph> patterns;
    for (unsigned id = 0; id < templates; ++id) {
        Model pattern;
        pattern.append(id, false);
        patterns.emplace_back(pattern.nodes, pattern.edges);
    }
    Model model;
    std::array<unsigned, templates> expected{};
    for (unsigned b = 0; b < blocks; ++b) {
        const auto id = b < templates ? b : static_cast<unsigned>(rng() % templates);
        // Ten templates have the right op types but the wrong bias input port.
        const bool swap_operand = id % 5 == id / 5 % 5;
        model.append(id, swap_operand);
        if (!swap_operand) {
            ++expected[id];
        }
    }
    const gsi::Graph host(model.nodes, model.edges);
    gsi::Matcher matcher(host.size(), 5);
    constexpr gsi::Options options{.closed_intermediates = true};
    std::size_t hits = 0, per_round = 0;
    for (unsigned id = 0; id < templates; ++id) {
        const auto count = matcher.count(host, patterns[id], options);
        if (count != expected[id]) {
            std::cerr << "Unexpected match count for template " << id << '\n';
            return 1;
        }
        hits += count != 0;
        per_round += count;
    }

    std::size_t matches = 0;
    const auto start = std::chrono::steady_clock::now();
    for (unsigned round = 0; round < rounds; ++round) {
        for (const auto& pattern : patterns) {
            matches += matcher.count(host, pattern, options);
        }
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    if (matches != rounds * per_round || elapsed.count() <= 0) {
        std::cerr << "Invalid measurement\n";
        return 1;
    }
    const auto seconds = elapsed.count();
    constexpr auto searches = templates * rounds;
    std::cout << "seed=" << seed << " blocks=" << blocks << " nodes=" << host.size()
              << " edges=" << host.edge_count() << " templates=" << templates
              << " rounds=" << rounds << '\n'
              << "hits=" << hits << "/" << templates << " (" << 100 * hits / templates
              << "%) matches/round=" << per_round << " total_matches=" << matches << '\n'
              << std::fixed << std::setprecision(2)
              << "templates/s=" << searches / seconds
              << " matches/s=" << static_cast<double>(matches) / seconds
              << " mean_us/template=" << 1e6 * seconds / searches << '\n';
    return 0;
}
