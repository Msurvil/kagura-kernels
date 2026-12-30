#include <gef/planner.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

int main() {
    using namespace gef;
    using Clock = std::chrono::steady_clock;
    constexpr Id n = 2000;
    constexpr unsigned seed = 20261229;
    std::minstd_rand rng(seed);
    std::vector<Node> nodes(n);
    std::vector<Edge> edges;
    for (Id v = 0; v < n; ++v) {
        if (v < 8) {
            nodes[v].kind = Kind::input;
            continue;
        }
        if (rng() % 31 == 0) nodes[v].kind = Kind::barrier;
        nodes[v].domain = rng() % 12 == 0;
        const Id window = (std::min)(v, 48u);
        const Id p = v - 1 - static_cast<Id>(rng() % window);
        edges.push_back({p, v});
        if (rng() % 100 < 40) {
            const Id range = rng() % 4 == 0 ? v : window;
            Id q = v - 1 - static_cast<Id>(rng() % range);
            if (q == p) q = (q + 1) % v;
            edges.push_back({q, v});
        }
    }

    Planner planner(n, edges.size());
    const auto initial = planner.plan(nodes, edges);
    if (initial.status != Status::ok || !initial.horizontal_merges || !initial.vertical_merges)
        return 1;
    const Id count = initial.group_count();
    std::printf("seed=%u  nodes=%u  edges=%zu  groups=%u  vertical=%u  horizontal=%u\n",
                seed, n, edges.size(), count, initial.vertical_merges, initial.horizontal_merges);
    for (int i = 0; i < 50; ++i) {
        if (planner.plan(nodes, edges).group_count() != count) return 1;
    }
    std::array<double, 501> samples{};
    Id checksum = 0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto start = Clock::now();
        const auto plan = planner.plan(nodes, edges);
        const auto stop = Clock::now();
        if (plan.status != Status::ok || plan.group_count() != count) return 1;
        checksum += plan.group_of[(i * 37) % n];
        samples[i] = std::chrono::duration<double, std::milli>(stop - start).count();
    }
    std::ranges::sort(samples);
    const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    const double median = samples[samples.size() / 2];
    std::printf("runs=%zu  mean=%.4f ms  median=%.4f ms  p95=%.4f ms\n",
                samples.size(), mean, median, samples[(samples.size() - 1) * 95 / 100]);
    std::printf("%.0f graphs/s  %.2f Mnodes/s  checksum=%u  median < 2 ms: %s\n",
                1000.0 / mean, n / (1000.0 * mean), checksum, median < 2.0 ? "yes" : "no");
    return 0;
}
