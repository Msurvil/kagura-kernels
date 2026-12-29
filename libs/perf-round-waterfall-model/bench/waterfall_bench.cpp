#include "waterfall/export.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace waterfall;
using Clock = std::chrono::steady_clock;
constexpr std::size_t sweeps = 50'000;
constexpr unsigned seed = 20261229;

struct Projection {
    std::array<Row, 6> rows;
    Tornado ranks;
};

// One synthetic decode/verify round with two equal-sized transfer blocks.
Projection simulate(std::mt19937* rng, std::span<Tornado> rankings = {}) {
    const auto duration = [rng](double ms) {
        if (!rng) {
            return ms;
        }
        const double u = static_cast<double>((*rng)()) / 4294967296.0;
        return ms * (0.90 + 0.20 * u);
    };
    Round round({1200.0, 80.0, 32.0, 10.0, 120.0}, 4.0);
    const auto launch = round.add({Lane::GraphLaunchOverhead, duration(0.6)});
    const auto gpu = round.add({Lane::GpuCompute, duration(3.4),
                                {.hbm_bytes = 2.4e9, .flops = 300e9}}, {launch});
    const auto cpu = round.add({Lane::CpuMoE, duration(5.0), {.ddr5_bytes = 240e6}}, {launch});
    const auto read_a = round.add({Lane::StorageRead, duration(1.45), {.nvme_bytes = 12e6}}, {gpu});
    const auto read_b = round.add({Lane::StorageRead, duration(1.45), {.nvme_bytes = 12e6}}, {read_a});
    const auto copy_a = round.add({Lane::PcieH2D, duration(1.3), {.pcie_bytes = 32e6}}, {read_b});
    const auto copy_b = round.add({Lane::PcieH2D, duration(1.3), {.pcie_bytes = 32e6}}, {copy_a, read_b});
    const auto verify = round.add({Lane::GpuCompute, duration(2.2),
                                   {.hbm_bytes = 2.16e9, .flops = 180e9}}, {gpu, cpu, copy_b});
    round.add({Lane::SyncTail, duration(0.4)}, {verify});

    const Change overlap[]{RemoveEdge{gpu, read_a}, AddEdge{launch, read_a}};
    const Change stream[]{RemoveEdge{read_b, copy_a}, AddEdge{read_a, copy_a}};
    const Change kernel[]{ScaleLane{Lane::CpuMoE, 0.70}};
    const Change fusion[]{ScaleLane{Lane::GraphLaunchOverhead, 0.40}};
    const Change precision[]{ScaleLane{Lane::GpuCompute, 0.65, 0.60}};
    const Wave waves[]{
        {"Dual-lane I/O overlap", overlap}, {"Sub-block H2D streaming", stream},
        {"CPU VNNI 2-row kernel", kernel}, {"Graph island fusion", fusion},
        {"Mixed-precision VRAM core", precision}
    };
    WaterfallProjector projector(round);
    Projection result;
    projector.project(waves, result.rows, rankings);
    result.ranks = rankings.empty() ? projector.tornado() : rankings.back();
    return result;
}

void print_example() {
    std::array<Tornado, 6> rankings;
    const auto example = simulate(nullptr, rankings);
    std::cout << "Nominal waterfall (4 tokens per round)\n" << to_markdown(example.rows)
              << "\nMost sensitive lane at each step (+/-10% time)\n";
    for (std::size_t i = 0; i < rankings.size(); ++i) {
        const auto& top = rankings[i].front();
        std::cout << example.rows[i].name << "  " << lane_name(top.lane)
                  << "  width " << top.width_ms() << " ms\n";
    }
    std::cout << "\nFinal lane sensitivity (+/-10% time)\n"
              << "| Lane | Saved ms | Cost ms | Width ms |\n|:---|---:|---:|---:|\n";
    for (const auto& item : example.ranks) {
        std::cout << "| " << lane_name(item.lane) << " | " << item.saved_ms
                  << " | " << item.cost_ms << " | " << item.width_ms() << " |\n";
    }
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(3);
    print_example();
    std::mt19937 rng(seed);
    std::vector<double> latency_us(sweeps);
    std::vector<double> throughput(sweeps);
    double total_tok_s = 0.0;
    double total_width = 0.0;
    const auto begin = Clock::now();
    for (std::size_t i = 0; i < sweeps; ++i) {
        const auto start = Clock::now();
        const auto scenario = simulate(&rng);
        const auto stop = Clock::now();
        latency_us[i] = std::chrono::duration<double, std::micro>(stop - start).count();
        throughput[i] = scenario.rows.back().metrics.tok_s;
        total_tok_s += throughput[i];
        total_width += scenario.ranks.front().width_ms();
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    std::sort(latency_us.begin(), latency_us.end());
    std::sort(throughput.begin(), throughput.end());
    std::cout << "\nMonte Carlo sweeps " << sweeps << "  seed " << seed
              << "\nSweeps/s " << sweeps / seconds
              << "\nLatency us  mean " << seconds * 1e6 / sweeps
              << "  p50 " << latency_us[sweeps / 2 - 1]
              << "  p95 " << latency_us[sweeps * 95 / 100 - 1]
              << "\nProjected tok/s  mean " << total_tok_s / sweeps
              << "  p05 " << throughput[sweeps / 20 - 1]
              << "  p95 " << throughput[sweeps * 95 / 100 - 1]
              << "\nMean top sensitivity width ms " << total_width / sweeps << '\n';
}
