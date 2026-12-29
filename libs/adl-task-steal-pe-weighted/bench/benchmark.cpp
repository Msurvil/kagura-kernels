// SPDX-License-Identifier: MIT
#include <adl/task_steal.hpp>
#include "dot.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace adl;
using Clock = std::chrono::steady_clock;
constexpr std::array<std::uint32_t, 8> rows{64, 48, 80, 64, 128, 16, 48, 64};
constexpr std::size_t width = 512, max_columns = 160;
constexpr std::uint32_t height = 4;
constexpr std::size_t warmup = 50;

struct alignas(64) Output {
    std::array<std::int32_t, max_columns> values{};
    bool operator==(const Output&) const = default;
};

struct Projection {
    std::array<Expert, rows.size()> experts{};
    std::array<std::size_t, rows.size()> offsets{};
    std::vector<std::uint8_t> inputs;
    std::vector<std::int8_t> weights;
    std::vector<Output> output;

    explicit Projection(bool skew) {
        std::size_t total = 0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            offsets[i] = total;
            experts[i] = {rows[i], skew ? (i == 4 ? 160u : 8u) : 32u};
            total += rows[i];
        }
        inputs.resize(total * width);
        weights.resize(rows.size() * max_columns * width);
        output.resize(total);
        std::mt19937 random(409);
        for (auto& x : inputs) x = static_cast<std::uint8_t>(random());
        for (auto& w : weights) w = static_cast<std::int8_t>(random());
    }

    void project(Tile tile, example::Dot dot) noexcept {
        const auto i = tile.expert;
        const auto* matrix = weights.data() + i * max_columns * width;
        for (auto r = tile.row_begin; r < tile.row_end; ++r) {
            const auto row = offsets[i] + r;
            const auto* x = inputs.data() + row * width;
            for (std::size_t col = 0; col < experts[i].units_per_row; ++col)
                output[row].values[col] = dot(x, matrix + col * width, width);
        }
    }
};

struct Measurements {
    std::vector<double> us;

    double percentile(std::size_t p) const {
        return us[(us.size() * p + 99) / 100 - 1];
    }
};

void benchmark(std::span<const Core> cores, std::size_t samples, example::Dot dot,
               const char* name, bool skew, bool simulate) {
    Scheduler pool(cores);
    Projection model(skew);
    for (std::uint32_t i = 0; i < rows.size(); ++i)
        model.project({i, i, 0, rows[i]}, example::scalar);
    const auto reference = model.output;

    Measurements baseline, weighted;
    baseline.us.reserve(samples);
    weighted.us.reserve(samples);
    double ratio = 0;
    std::size_t steals = 0;
    const auto work = [&](std::size_t worker, Tile tile) noexcept {
        model.project(tile, dot);
        // A separate sensitivity run models a lower E throughput by doing
        // the same projection twice. Both policies use this exact callback.
        if (simulate && cores[worker] == Core::efficiency) model.project(tile, dot);
    };

    for (std::size_t i = 0; i < warmup + samples; ++i) {
        for (std::size_t half = 0; half < 2; ++half) {
            const bool use_steal = (i + half) % 2 != 0;
            const auto policy = use_steal ? Policy::weighted_steal : Policy::uniform_static;
            std::fill(model.output.begin(), model.output.end(), Output{});
            const auto start = Clock::now();
            pool.dispatch(model.experts, height, work, policy);
            const auto stop = Clock::now();
            if (model.output != reference) {
                std::fprintf(stderr, "projection mismatch\n");
                std::exit(1);
            }
            if (i < warmup) continue;
            auto& times = use_steal ? weighted : baseline;
            times.us.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
            if (use_steal) {
                ratio += pool.ratio();
                for (std::size_t j = 0; j < pool.size(); ++j) steals += pool.stats(j).stolen;
            }
        }
    }
    std::sort(baseline.us.begin(), baseline.us.end());
    std::sort(weighted.us.begin(), weighted.us.end());
    const double reduction = 100 * (1 - weighted.percentile(99) / baseline.percentile(99));
    std::printf("%-17s %10.1f %10.1f %10.1f %10.1f %9.1f%% %8.2f %8.1f\n",
                name, baseline.percentile(50), baseline.percentile(99),
                weighted.percentile(50), weighted.percentile(99), reduction,
                ratio / static_cast<double>(samples), static_cast<double>(steals) / static_cast<double>(samples));
}
} // namespace

int main(int argc, char** argv) {
    std::size_t samples = 1000;
    const std::string_view layout = argc > 2 ? argv[2] : "PPEE";
    if (argc > 1) {
        const std::string_view arg(argv[1]);
        const auto [end, error] = std::from_chars(arg.data(), arg.data() + arg.size(), samples);
        if (end != arg.data() + arg.size() || error != std::errc{}) samples = 0;
    }
    if (argc > 3 || samples < 100 || samples > 1000000 || layout.empty() ||
        layout.find_first_not_of("PE") != std::string_view::npos) {
        std::fprintf(stderr, "usage: adl_bench [pairs=1000 (100..1000000)] [layout=PPEE]\n");
        return 2;
    }
    std::vector<Core> cores;
    for (char c : layout) cores.push_back(c == 'P' ? Core::performance : Core::efficiency);
    const auto kernels = example::detect();
    std::printf("%s, %s (unpinned), %zu warmup + %zu timed pairs, microseconds\n",
                kernels.name(), layout.data(), warmup, samples);
    std::puts("workload          static p50 static p99  steal p50  steal p99   p99 drop mean P:E   stolen");
    benchmark(cores, samples, kernels.fastest(), "balanced", false, false);
    benchmark(cores, samples, kernels.fastest(), "skewed", true, false);
    if (layout.find('P') != layout.npos && layout.find('E') != layout.npos)
        benchmark(cores, samples, kernels.fastest(), "skewed (2x E job)", true, true);
}
