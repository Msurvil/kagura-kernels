#include "ttft/report.hpp"
#include "ttft/simulator.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {

using ttft::Architecture;
constexpr std::array architectures{Architecture::naive, Architecture::ring, Architecture::stacked};
constexpr auto rows_per_sweep = ttft::prompt_sweep.size() * architectures.size();
using Sweep = std::array<ttft::Result, rows_per_sweep>;

struct Scenario {
    std::string_view label;
    double ttft::Hardware::*rate;
    double factor;
};

constexpr std::array scenarios{
    Scenario{"Baseline", nullptr, 1},
    Scenario{"NVMe x0.5", &ttft::Hardware::nvme_gbps, 0.5},
    Scenario{"NVMe x2", &ttft::Hardware::nvme_gbps, 2},
    Scenario{"DDR5 x0.5", &ttft::Hardware::ddr5_gbps, 0.5},
    Scenario{"DDR5 x2", &ttft::Hardware::ddr5_gbps, 2},
    Scenario{"PCIe x0.5", &ttft::Hardware::pcie_gbps, 0.5},
    Scenario{"PCIe x2", &ttft::Hardware::pcie_gbps, 2},
    Scenario{"GPU x0.5", &ttft::Hardware::gpu_tflops, 0.5},
    Scenario{"GPU x2", &ttft::Hardware::gpu_tflops, 2},
    Scenario{"CPU x0.5", &ttft::Hardware::cpu_tflops, 0.5},
    Scenario{"CPU x2", &ttft::Hardware::cpu_tflops, 2},
};

Sweep sweep(const ttft::Simulator& simulator) {
    Sweep rows;
    std::size_t index = 0;
    for (auto tokens : ttft::prompt_sweep) {
        const ttft::Request request{tokens, tokens / 4, tokens / 8};
        for (auto arch : architectures) {
            rows[index++] = simulator.simulate(request, arch);
        }
    }
    return rows;
}

void measure(std::ostream& out) {
    // Reuse one configured simulator. Exclude report formatting and setup.
    using Clock = std::chrono::steady_clock;
    const ttft::Simulator simulator;
    constexpr std::size_t repeats = 64;
    std::array<double, 9> samples{};
    double checksum = 0;
    for (auto& us : samples) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repeats; ++i) {
            for (const auto& row : sweep(simulator)) {
                checksum += row.ttft_ms;
            }
        }
        const std::chrono::duration<double, std::micro> duration = Clock::now() - start;
        us = duration.count() / (repeats * rows_per_sweep);
    }
    std::sort(samples.begin(), samples.end());
    const auto median = samples[samples.size() / 2];
    out << std::fixed << std::setprecision(3)
        << "Host benchmark (median of " << samples.size() << " batches of "
        << repeats * rows_per_sweep << " baseline simulations)\n\n"
        << median << " us/simulation, " << 1e6 / median << " simulations/s, "
        << checksum << " ms checksum\n";
}

} // namespace

int main(int argc, char** argv) {
    const bool csv = argc == 2 && std::string_view(argv[1]) == "--csv";
    if (argc > 1 && !csv) {
        std::cerr << "Usage: ttft_sim_bench [--csv]\n";
        return 2;
    }
    std::array<ttft::Result, scenarios.size() * rows_per_sweep> rows;
    std::size_t offset = 0;
    if (!csv) {
        std::cout << "# TTFT waterfall\n\n512-token chunks, Zipf exponent 1.1. "
                     "Stacked reuses 1/4 and skips 1/8 of each prompt, rounded down.\n\n"
                     "Baseline uses 7/90/24 GB/s NVMe/DDR5/PCIe and 80/1.5 TFLOP/s GPU/CPU.\n";
    }
    for (const auto& scenario : scenarios) {
        ttft::Config config;
        if (scenario.rate != nullptr) {
            config.hardware.*scenario.rate *= scenario.factor;
        }
        const auto group = sweep(ttft::Simulator(config));
        if (csv) {
            std::copy(group.begin(), group.end(), rows.data() + offset);
            offset += group.size();
        } else {
            std::cout << "\n## " << scenario.label << "\n\n";
            ttft::write_report(std::cout, group);
        }
    }
    if (csv) {
        ttft::write_report(std::cout, rows, ttft::Format::csv);
    } else {
        std::cout << '\n';
    }
    measure(csv ? std::cerr : std::cout);
    return std::cout ? 0 : 1;
}
