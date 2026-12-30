#include "gpcut/partition.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace bench {
using gpcut::Cost;
using gpcut::Edge;
using gpcut::Index;
constexpr unsigned seed = 20260418;
constexpr Index samples = 101;
constexpr Index warmups = 5;

void measure(gpcut::Workspace& workspace, gpcut::Graph graph) {
    using Clock = std::chrono::steady_clock;
    std::vector<Index> placement(graph.compute.size() / 2);
    std::array<Cost, 2> load{};
    std::array<double, samples> elapsed{};
    gpcut::Result result{};
    for (Index i = 0; i < warmups; ++i) {
        result = workspace.partition(graph, placement, load);
        if (!result) std::abort();
    }
    for (double& us : elapsed) {
        const auto begin = Clock::now();
        const auto cut = workspace.partition(graph, placement, load);
        const auto end = Clock::now();
        if (!cut || cut.total_cost != result.total_cost || cut.transfer_bytes != result.transfer_bytes) {
            std::abort();
        }
        us = std::chrono::duration<double, std::micro>(end - begin).count();
    }
    std::sort(elapsed.begin(), elapsed.end());
    const double mean = std::accumulate(elapsed.begin(), elapsed.end(), 0.0) / samples;
    const auto [low, high] = std::minmax(load[0], load[1]);
    const double balance = 100.0 * static_cast<double>(low) / static_cast<double>(high);
    std::cout << std::fixed << std::setprecision(2)
              << "nodes=" << placement.size() << " edges=" << graph.edges.size()
              << " cost_per_byte=" << graph.cost_per_byte
              << " mean_us=" << mean << " p50_us=" << elapsed[samples / 2]
              << " p95_us=" << elapsed[samples * 95 / 100]
              << " cuts/s=" << 1e6 / mean
              << " Mnodes/s=" << static_cast<double>(placement.size()) / mean
              << " load=" << load[0] << "/" << load[1] << " balance=" << balance << "%"
              << " cut_edges=" << result.cut_edges << " bytes=" << result.transfer_bytes
              << " total=" << result.total_cost << '\n';
}

void run(Index n) {
    std::mt19937 rng(seed);
    std::vector<Cost> costs(2 * n);
    std::vector<Edge> edges;
    edges.reserve(3 * n);
    for (Index v = 0; v < n; ++v) {
        // Alternate preferred devices in blocks, with scattered exceptions.
        const Index preferred = (v / 32 % 2) ^ (rng() % 4 == 0);
        const Cost base = 1024 + rng() % 1024;
        costs[2 * v + preferred] = base;
        costs[2 * v + (preferred ^ 1)] = base + 256 + rng() % 3072;
        if (v > 0) edges.push_back({v - 1, v, 64 + rng() % 449});
        if (v > 1) edges.push_back({v - 2 - rng() % std::min<Index>(v - 1, 15), v, 32 + rng() % 225});
        if (v > 16) edges.push_back({rng() % (v - 16), v, 32 + rng() % 97});
    }
    gpcut::Workspace workspace(n, edges.size());
    for (Cost price : {1u, 4u}) {
        bench::measure(workspace, {2, costs, edges, price});
    }
}
} // namespace bench

int main() {
    std::cout << "two devices, seed=" << bench::seed << " warmups=" << bench::warmups
              << " samples=" << bench::samples << " balance=min/max compute\n";
    for (gpcut::Index n : {256u, 2048u, 8192u}) bench::run(n);
    return 0;
}
