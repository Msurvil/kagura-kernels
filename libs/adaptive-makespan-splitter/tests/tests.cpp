// SPDX-License-Identifier: MIT
#include "makespan/simulator.hpp"
#include "../examples/workloads.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace makespan;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #expr); } while (false)

template<class Exception, class F>
void expect_error(F test) {
    try {
        test();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Expected exception was not thrown");
}

bool near(double x, double y) {
    return x == y || (std::isfinite(x) && std::isfinite(y) &&
        std::abs(x - y) <= 1e-12 * std::max({1.0, std::abs(x), std::abs(y)}));
}

void verify_partition(const Layer& l, const Split& split) {
    CHECK(split.k_cpu == split.cpu_ram + split.cpu_nvme);
    CHECK(split.cpu_ram + split.gpu_ram == l.ram_hits);
    CHECK(split.cpu_nvme + split.gpu_nvme == l.nvme_misses);
    CHECK(!split.cpu_nvme || !split.gpu_ram);
    CHECK(split.pct >= 0.0 && split.pct <= 100.0);
    CHECK(count_for_pct(l.cold(), split.pct) == split.k_cpu);
    CHECK(split.makespan_us == std::max(split.gpu_us, split.cpu_us));
}

// Independent oracle. Schedule every k with actual release events and find
// the first global epsilon tie in a separate pass (ties are not transitive).
void exhaustive_check(const Layer& layer, int trial) {
    std::vector<double> finishes;
    finishes.reserve(static_cast<std::size_t>(layer.cold() + 1));
    for (Count k = 0; k <= layer.cold(); ++k) {
        const Events event = simulate_layer(layer, k);
        finishes.push_back(event.makespan_us);
        const Split split = evaluate_layer_split(layer, k);
        verify_partition(layer, split);
        CHECK(split.k_cpu == k);
        CHECK(near(event.gpu_us, split.gpu_us));
        CHECK(near(event.cpu_us, split.cpu_us));
    }
    const double minimum = *std::min_element(finishes.begin(), finishes.end());
    const auto first = std::find_if(finishes.begin(), finishes.end(),
        [minimum](double t) { return t <= minimum + tie_epsilon_us; });
    const Count expected = static_cast<Count>(first - finishes.begin());
    const auto actual = solve_layer_split(layer);
    verify_partition(layer, actual);
    if (actual.k_cpu != expected) {
        std::cerr << "trial " << trial << " expected k=" << expected << " got " << actual.k_cpu
                  << " V/R/D=" << layer.vram_hits << '/' << layer.ram_hits << '/'
                  << layer.nvme_misses << '\n';
        throw std::runtime_error("Discrete optimum mismatch");
    }
    CHECK(near(actual.makespan_us, *first));
}

void exhaustive() {
    std::mt19937 engine(0x42abc);
    const auto random = [&](std::uint32_t bound) {
        return std::uniform_int_distribution<std::uint32_t>(0, bound)(engine);
    };
    for (int i = 0; i < 10'000; ++i) {
        Layer l{};
        l.vram_hits = random(128);
        l.ram_hits = i % 10 == 0 ? 0 : random(64);
        l.nvme_misses = i % 7 == 0 ? 0 : random(48);
        l.expert_bytes = 1 + random(2U << 20);
        l.bandwidth.cpu_gbps = i % 71 == 0 ? 0 : 1.0 + random(999) / 10.0;
        l.bandwidth.pcie_gbps = i % 67 == 0 ? 0 : 1.0 + random(999) / 10.0;
        l.bandwidth.nvme_gbps = i % 79 == 0 ? 0 : 1.0 + random(249) / 10.0;
        l.cpu_launch_us = random(200);
        l.gpu_launch_us = random(100);
        l.h2d_overlap_factor = random(10) / 10.0;
        l.gpu_compute_us_per_expert = random(20);
        if (i % 4 == 0) {
            l.gpu_compute_us_per_expert = 0;
        }
        if (i % 5 == 0) {
            l.expert_bytes = 1000;
            l.bandwidth = {1.0 + random(3), 1.0 + random(3), 1.0 + random(3)};
            l.cpu_launch_us = random(3);
            l.gpu_launch_us = random(3);
            l.gpu_compute_us_per_expert = 0;
            l.h2d_overlap_factor = 0;
        }
        exhaustive_check(l, i);
    }
    std::cout << "10000 randomized states, every k replayed, 0 discrepancies\n";
}

void boundaries() {
    Layer l{};
    CHECK(solve_layer_split(l).makespan_us == 0);
    l.vram_hits = 55;
    l.gpu_launch_us = 5;
    l.gpu_compute_us_per_expert = 2;
    CHECK(solve_layer_split(l).pct == 0);
    CHECK(solve_layer_split(l).gpu_us == 115);

    l = {0, 5, 0, 1000, {1, 1, 1}};
    CHECK(solve_layer_split(l).k_cpu == 2);
    CHECK(solve_layer_split(l).pct == 40);
    l.gpu_launch_us = tie_epsilon_us * 0.5;
    CHECK(solve_layer_split(l).k_cpu == 2);
    l.gpu_launch_us = tie_epsilon_us * 2.0;
    CHECK(solve_layer_split(l).k_cpu == 3);
    l.cpu_launch_us = 1000;
    CHECK(solve_layer_split(l).k_cpu == 0);
    l.cpu_launch_us = 0;
    l.gpu_launch_us = 1000;
    CHECK(solve_layer_split(l).k_cpu == 5);
    CHECK(solve_layer_split(l).gpu_us == 0);
    l.vram_hits = 1;
    CHECK(solve_layer_split(l).gpu_us == 1000);

    l = {0, 40, 0, 1000, {9.5e9, 9.5e9, 10}};
    CHECK(solve_layer_split(l).k_cpu == 11);
    exhaustive_check(l, -1);
    l = {2, 2, 3, 4000, {2, 1, 1}, 1, 1, 0.5, 1};
    const auto replay = simulate_layer(l, 3);
    CHECK(replay.cpu_us == 14 && replay.gpu_us == 11);
    CHECK(replay.observed.cpu.bytes == 12'000 && replay.observed.cpu.busy_us == 6);
    CHECK(replay.observed.pcie.bytes == 8000 && replay.observed.pcie.busy_us == 8);
    CHECK(replay.observed.nvme.bytes == 12'000 && replay.observed.nvme.busy_us == 12);
    exhaustive_check(l, -2);
    l.bandwidth.cpu_gbps = 0;
    CHECK(solve_layer_split(l).pct == 0);
    l.bandwidth = {1, 0, 1};
    l.h2d_overlap_factor = 1;
    CHECK(solve_layer_split(l).pct == 100);
    CHECK(std::isfinite(solve_layer_split(l).makespan_us));
    l.bandwidth = {0, 0, 1};
    CHECK(!std::isfinite(solve_layer_split(l).makespan_us));
    CHECK(solve_layer_split(l).pct == 0);
    l.bandwidth = {1, 2, 0};
    CHECK(std::isinf(solve_layer_split(l).makespan_us));
    CHECK(solve_layer_split(l).pct == 0);
    l.nvme_misses = 0;
    CHECK(std::isfinite(solve_layer_split(l).makespan_us));

    // Near-equal launch times must cancel before adding tiny per-expert work.
    l = {0, 31, 0, 1000, {10, 26, 1}, 1e16, 1e16};
    CHECK(solve_layer_split(l).k_cpu == 5);
    exhaustive_check(l, -3);

    // Rounding the inverse of a full queue up to its size would select k=1,
    // even though the last read must move to the CPU to meet the optimum.
    l = {0, 2, 1'000'000'000, 1000, {1e8, 12'500'000, 1}};
    CHECK(solve_layer_split(l).k_cpu == 3);

    constexpr auto huge = std::numeric_limits<std::uint32_t>::max();
    l = {0, 0, huge, 1000, {1, 0.5, 0.1}};
    const auto storm = solve_layer_split(l);
    CHECK(storm.k_cpu == 1 && storm.cpu_nvme == 1);
    CHECK(storm.makespan_us == huge * 10.0 + 1.0);
    l.ram_hits = huge;
    l.bandwidth = {1, 1, 4};
    CHECK(solve_layer_split(l).k_cpu == huge);
    l.bandwidth.pcie_gbps = 0;
    CHECK(solve_layer_split(l).k_cpu == 2ULL * huge);
    verify_partition(l, solve_layer_split(l));

    CHECK(count_for_pct(10, 25) == 3);
    CHECK(count_for_pct(0, 100) == 0);
    expect_error<std::out_of_range>([&] { (void)evaluate_layer_split(l, l.cold() + 1); });
    expect_error<std::out_of_range>([&] { (void)simulate_layer(l, l.cold() + 1); });
    expect_error<std::invalid_argument>([] { (void)count_for_pct(10, 101); });
    l.h2d_overlap_factor = -0.1;
    expect_error<std::invalid_argument>([&] { (void)solve_layer_split(l); });
    l.h2d_overlap_factor = 0;
    l.expert_bytes = 0;
    expect_error<std::invalid_argument>([&] { (void)solve_layer_split(l); });
    l.expert_bytes = 10;
    l.cpu_launch_us = std::numeric_limits<double>::quiet_NaN();
    expect_error<std::invalid_argument>([&] { (void)solve_layer_split(l); });
}

void online() {
    BandwidthEstimator filter({20, 10, 5});
    CHECK(filter.estimate().cpu_gbps == 20);
    filter.observe({{1'000'000, 0.01}, {1'000'000, 1e8}, {1'000'000, 200}});
    auto bw = filter.estimate();
    CHECK(near(bw.cpu_gbps, 24) && near(bw.pcie_gbps, 9) && bw.nvme_gbps == 5);
    filter.observe({{1, 0}, {0, 1}, {1, std::numeric_limits<double>::quiet_NaN()}});
    CHECK(bw.cpu_gbps == filter.estimate().cpu_gbps);
    CHECK(bw.pcie_gbps == filter.estimate().pcie_gbps);
    CHECK(bw.nvme_gbps == filter.estimate().nvme_gbps);
    for (int i = 0; i < 200; ++i) {
        filter.observe({{1'000'000, 25}, {1'000'000, 50}, {1'000'000, 100}});
    }
    bw = filter.estimate();
    CHECK(near(bw.cpu_gbps, 40) && near(bw.pcie_gbps, 20) && near(bw.nvme_gbps, 10));
    BandwidthEstimator disabled({0, 1, 1});
    disabled.observe({{10, 1}, {}, {}});
    CHECK(disabled.estimate().cpu_gbps == 0);
    expect_error<std::invalid_argument>([] { (void)BandwidthEstimator({}, 1.1); });
    expect_error<std::invalid_argument>([] { (void)SplitHysteresis(-1); });

    Layer l{0, 5, 0, 1000, {1, 0.99, 1}};
    SplitHysteresis stable;
    CHECK(stable.choose(l).k_cpu == 3);
    for (int i = 0; i < 20; ++i) {
        l.bandwidth.pcie_gbps = i % 2 ? 0.99 : 1.01;
        const auto exact = solve_layer_split(l);
        CHECK(exact.k_cpu == (i % 2 ? 3U : 2U));
        const auto held = stable.choose(l);
        CHECK(held.k_cpu == 3);
        CHECK(held.makespan_us <= exact.makespan_us * 1.02);
    }
    l.bandwidth.pcie_gbps = 10;
    CHECK(stable.choose(l).k_cpu == 0);
    l.bandwidth.pcie_gbps = 0;
    CHECK(stable.choose(l).k_cpu == 5);
}

void simulation() {
    const std::array<Layer, 1> first{{{0, 100, 0, 1000, {1, 4, 1}}}};
    OnlineSimulator learner({1, 1, 1}, 1.0);
    CHECK(learner.simulate_round(first) == 50.0);
    CHECK(learner.estimate().pcie_gbps == 2.0);
    CHECK(learner.simulate_round(first) == 33.0);

    for (const auto& regime : workloads::regimes) {
        const auto layers = workloads::trace(regime);
        CHECK(layers.size() == 40 && layers.front().vram_hits == 20 && layers[19].vram_hits == 95);
        const auto optimal = simulate_optimal_round(layers);
        OnlineSimulator online_sim;
        const double cold = online_sim.simulate_round(layers);
        const double warm = online_sim.simulate_round(layers);
        CHECK(optimal > 0 && optimal <= cold + 1e-6 && optimal <= warm + 1e-6);
        std::cout << regime.name << " optimal " << optimal << " online " << cold
                  << " warm " << warm << " us\n";
        for (double pct : {0.0, 25.0, 30.0, 50.0, 100.0}) {
            const double fixed = simulate_static_round(layers, pct);
            CHECK(optimal <= fixed + 1e-6);
            CHECK(cold <= fixed + 1e-6);
            CHECK(warm <= fixed + 1e-6);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view suite(argv[1]);
        if (suite == "exhaustive") {
            exhaustive();
        } else if (suite == "boundaries") {
            boundaries();
        } else if (suite == "online") {
            online();
        } else if (suite == "simulation") {
            simulation();
        } else {
            throw std::invalid_argument("Unknown test suite");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
