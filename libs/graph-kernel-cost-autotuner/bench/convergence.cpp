#include "gkca/search.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <iterator>
#include <random>

namespace {

constexpr std::uint32_t tiles_m[]{1,2,4,6,8,10,12,16,20,24,32,48};
constexpr std::uint32_t tiles_n[]{8,12,16,20,24,32,40,48,56,64,80,96};
constexpr std::uint32_t unrolls[]{1,2,3,4,5,6,8,10};
constexpr auto count = std::size(tiles_m) * std::size(tiles_n) * std::size(unrolls);
constexpr unsigned seed = 2026, trials = 64, repeats = 32;
using Seeds = std::array<std::uint32_t, trials>;

// Synthetic fused map and row reduction. Account for padded tiles, loading
// column biases, row accumulators, loop control and live data pressure.
struct Model {
    std::uint32_t rows, columns;

    gkca::Cost operator()(gkca::Schedule s) const {
        const auto [m, n, u] = s;
        const auto tiles = ((rows + m - 1) / m) * ((columns + n - 1) / n);
        const auto groups = (n + u - 1) / u;
        const auto work = 96 + 8*n + 24*m + m*groups*(4*u + 6);
        const auto pressure = m*n*(4*m + n + 2*u*u);
        return static_cast<gkca::Cost>(std::uint64_t{tiles} * (64*work + pressure) / 64);
    }
};

gkca::Winner exhaustive(const gkca::Grid& grid, Model model) {
    gkca::Winner best{grid.at(0), model(grid.at(0)), 1};
    for (std::uint32_t i = 1; i < grid.size(); ++i) {
        const auto s = grid.at(i);
        const auto cost = model(s);
        if (cost < best.cost) {
            best = {s, cost, i + 1};
        }
    }
    return best;
}

// Only the harness sees the optimum. Stop timing a trial on its first hit
// or when the selector runs out of candidates.
template<class Policy>
gkca::Result trial(const gkca::Grid& grid, Model model, gkca::Cost optimum, Policy policy) {
    gkca::Search search(grid, grid.size(), policy);
    while (auto point = search.next()) {
        const auto cost = model(*point);
        search.observe(cost);
        if (cost == optimum) {
            break;
        }
    }
    return search.result();
}

template<class MakePolicy>
unsigned measure(const char* name, const gkca::Grid& grid, Model model, gkca::Cost optimum,
                 const Seeds& seeds, MakePolicy make_policy) {
    std::array<unsigned, trials> steps{};
    unsigned hits = 0, hit_steps = 0;
    double gap = 0;
    for (const auto value : seeds) {
        const auto result = trial(grid, model, optimum, make_policy(value));
        gap += static_cast<double>(result.best->cost - optimum) / optimum;
        if (result.best->cost == optimum) {
            steps[hits++] = result.evaluations;
            hit_steps += result.evaluations;
        }
    }
    std::sort(steps.begin(), steps.begin() + hits);
    const auto p95 = hits ? steps[(95*hits - 1) / 100] : 0;

    std::uint64_t evaluations = 0;
    const auto start = std::chrono::steady_clock::now();
    for (unsigned repeat = 0; repeat < repeats; ++repeat) {
        for (const auto value : seeds) {
            evaluations += trial(grid, model, optimum, make_policy(value)).evaluations;
        }
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const double us = std::chrono::duration<double, std::micro>(elapsed).count();
    std::printf("  %-10s hits=%u/%u  mean_to_hit=%.2f  p95=%u  mean_gap=%.4f%%"
                "  %.3f us/run  %.3f Meval/s\n", name, hits, trials,
                hits ? static_cast<double>(hit_steps) / hits : 0.0, p95, 100 * gap / trials,
                us / (trials * repeats), static_cast<double>(evaluations) / us);
    return hits;
}

} // namespace

int main() {
    const gkca::Grid grid(tiles_m, tiles_n, unrolls);
    std::array<std::uint8_t, count> visited{};
    gkca::Arm arms[std::size(tiles_m)];
    Seeds seeds{};
    std::mt19937 random(seed);
    for (auto& value : seeds) {
        value = static_cast<std::uint32_t>(random());
    }
    std::printf("seed=%u  schedules=%u  trials=%u  timed_repeats=%u\n",
                seed, grid.size(), trials, repeats);
    for (const Model model : {Model{768, 768}, Model{997, 1531}}) {
        const auto best = exhaustive(grid, model);
        const auto [m, n, u] = best.schedule;
        std::printf("%ux%u  optimum=%u ticks  tile=%ux%u  unroll=%u\n",
                    model.rows, model.columns, best.cost, m, n, u);
        const auto local = measure("coordinate", grid, model, best.cost, seeds, [&](auto value) {
            return gkca::CoordinateDescent{visited, value % grid.size()};
        });
        const auto bandit = measure("bandit", grid, model, best.cost, seeds, [&](auto value) {
            return gkca::Bandit{arms, value, 2 * model.rows * model.columns};
        });
        if (local == 0 || bandit != trials) {
            return 1;
        }
    }
    return 0;
}
