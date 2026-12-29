#include "mixed_router/simulator.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace mixed_router;

void measure(std::uint32_t tokens) {
    constexpr std::uint32_t rounds = 128;
    constexpr std::uint32_t k = 8;
    const auto data = make_synthetic_trace({{rounds, 1, tokens, k, 64}, 123, 1.1, 0.2});
    std::array<LayerView, rounds> inputs{};
    for (std::size_t i = 0; i < rounds; ++i) {
        inputs[i] = data.layer(i, 0);
    }
    const std::uint64_t vram[]{0x7}, ram_hi[]{0xffffffff}, ram_lo[]{0xffffffffff};
    const std::uint64_t nvme[]{~ram_lo[0]};
    const Residency residency{64, vram, ram_hi, ram_lo, nvme};
    const Policy policy{0.08f, 1, tokens, 0.5f};
    const auto n = tokens * k;
    std::vector<Decision> output(n);
    std::vector<std::uint32_t> scratch(n);
    std::uint64_t checksum = 0;
    std::size_t capped = 0;
    const auto run = [&](std::size_t calls) {
        for (std::size_t i = 0; i < calls; ++i) {
            const auto r = route_layer_precision(0, inputs[i % rounds], data.layer_sensitivity,
                                                  residency, policy, output, scratch);
            if (r.status != RouteStatus::ok) {
                throw std::runtime_error("Benchmark routing failed");
            }
            capped += r.hi_ram_fetches == policy.max_hi_ram_fetches_per_layer;
            checksum += r.hi_ram_fetches + static_cast<unsigned>(output[i % n].location);
        }
    };

    using Clock = std::chrono::steady_clock;
    constexpr std::size_t iterations = 32768;
    run(iterations); // Warm up the clocked workload.
    capped = 0;
    std::array<double, 9> timings{};
    for (double& timing : timings) {
        const auto begin = Clock::now();
        run(iterations);
        const auto elapsed = Clock::now() - begin;
        timing = std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
    }
    std::sort(timings.begin(), timings.end());
    std::cerr << "M=" << tokens << " K=" << k << " RAM_HI cap=" << tokens
              << "  " << std::fixed << std::setprecision(1) << timings[timings.size() / 2]
              << " ns/layer (median of " << timings.size() << " x " << iterations
              << ", cap reached " << 100.0 * static_cast<double>(capped) / (iterations * timings.size())
              << "%, checksum " << checksum << ")\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path input, save, all;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--help") {
                std::cout << "bench_mixed_router [--trace FILE] [--save-trace FILE] [--sweep FILE]\n"
                             "Writes the Pareto CSV to stdout and timing information to stderr.\n";
                return 0;
            }
            if (i + 1 == argc) {
                throw std::invalid_argument("Missing argument (see --help)");
            }
            if (option == "--trace") {
                input = argv[++i];
            } else if (option == "--save-trace") {
                save = argv[++i];
            } else if (option == "--sweep") {
                all = argv[++i];
            } else {
                throw std::invalid_argument("Unknown option (see --help)");
            }
        }
        measure(1);
        measure(4);
        const auto trace = input.empty() ? make_synthetic_trace() : load_binary_trace(input);
        if (!save.empty()) {
            save_binary_trace(trace, save);
        }
        constexpr double vram[]{1, 2, 4};
        constexpr double ram[]{2, 4, 8};
        constexpr float thresholds[]{0.05f, 0.12f, 0.2f, 0.32f, 0.5f};
        const auto rows = sweep(trace, vram, ram, thresholds);
        const auto frontier = pareto_frontier(rows);
        if (!all.empty()) {
            std::ofstream file(all);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            write_csv(file, rows);
            file.close();
        }
        std::cerr << trace.shape.layers << " layers x " << trace.shape.rounds << " rounds, "
                  << rows.size() << " configurations, " << frontier.size() << " Pareto rows\n";
        write_csv(std::cout, frontier);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "bench_mixed_router failed with " << e.what() << '\n';
        return 1;
    }
}
