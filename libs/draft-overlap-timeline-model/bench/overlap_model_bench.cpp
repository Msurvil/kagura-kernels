#include "draft_overlap/report.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace draft_overlap;
using Clock = std::chrono::steady_clock;
constexpr unsigned intervals = hit_intervals(Sweep::full);
constexpr std::uint64_t trace_length = 100'000;
constexpr std::uint64_t first_seed = 20261229;
constexpr unsigned repetitions = 64;

struct Options {
    std::string csv;
    std::string markdown;
    Sweep export_sweep = Sweep::baseline;
};

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--full") {
            options.export_sweep = Sweep::full;
        } else if ((arg == "--csv" || arg == "--markdown") && i + 1 < argc) {
            auto& path = arg == "--csv" ? options.csv : options.markdown;
            path = argv[++i];
            if (path.empty() || path.starts_with("--")) {
                throw std::invalid_argument("expected an output filename");
            }
        } else {
            throw std::invalid_argument("usage: overlap_model_bench [--csv FILE] [--markdown FILE] [--full]");
        }
    }
    if (!options.csv.empty() && options.csv == options.markdown) {
        throw std::invalid_argument("pick separate files for CSV and Markdown");
    }
    return options;
}

void export_table(const std::string& path, TableFormat format, Sweep sweep) {
    if (!path.empty()) {
        std::ofstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(path);
        write_tradeoffs(file, format, sweep);
        file.close();
    }
}

void print_timing(std::string_view name, std::uint64_t operations, Clock::duration elapsed) {
    const double seconds = std::chrono::duration<double>(elapsed).count();
    const double count = static_cast<double>(operations);
    std::cout << name << "  count=" << operations << "  seconds=" << seconds
              << "  ns/op=" << 1e9 * seconds / count << "  Mops/s=" << count / seconds / 1e6 << '\n';
}

void measure_expectations() {
    double checksum = 0.0;
    std::uint64_t rows = 0;
    const auto start = Clock::now();
    for (unsigned r = 0; r < repetitions; ++r) {
        visit_models(Sweep::full, {}, [&](const LayerModel& model, const Costs&) {
            for (unsigned i = 0; i <= intervals; ++i) {
                const auto mean = model.binomial(static_cast<double>(i) / intervals);
                checksum += mean.overlap_us + mean.speedup();
                ++rows;
            }
        });
    }
    const auto elapsed = Clock::now() - start;
    print_timing("Analytical row", rows, elapsed);
    std::cout << "Sweeps=" << repetitions << "  rows/sweep=" << rows / repetitions
              << "  checksum=" << checksum << '\n';
}

// A trace depends only on K and h. Reuse identical routing draws under all costs.
using Traces = std::array<std::vector<MissDistribution>, 9>;

Traces measure_traces() {
    Traces traces;
    for (auto& series : traces) {
        series.reserve(intervals + 1);
    }
    std::uint64_t count = 0;
    const auto start = Clock::now();
    visit_models(Sweep::baseline, {}, [&](const LayerModel& model, const Costs&) {
        for (unsigned i = 0; i <= intervals; ++i) {
            const double h = static_cast<double>(i) / intervals;
            traces[model.active()].push_back(
                MissDistribution::simulate(model.active(), h, trace_length, first_seed + count));
            ++count;
        }
    });
    const auto elapsed = Clock::now() - start;
    print_timing("Simulated layer", count * trace_length, elapsed);
    std::cout << "Traces=" << count << "  layers/trace=" << trace_length
              << "  first seed=" << first_seed << '\n';
    return traces;
}

bool print_frontiers(const Traces& traces) {
    double worst = 0.0;
    std::size_t worst_k = 0;
    double worst_h = 0.0;
    double worst_exact = 0.0;
    double worst_trace = 0.0;
    Costs worst_costs;
    std::cout << "\nWDDM delays in us, h values in [0,1], peak speedup on the 0.01 grid\n"
              << " K threads launch sync  min_hits max_hidden_misses  strict_h  balance_h     h_1pct"
                 "  peak_h  speedup\n";
    visit_models(Sweep::full, {}, [&](const LayerModel& model, const Costs& costs) {
        const auto frontier = model.frontier();
        double peak = 0.0;
        double peak_h = 0.0;
        for (unsigned i = 0; i <= intervals; ++i) {
            const double h = static_cast<double>(i) / intervals;
            const auto exact = model.binomial(h);
            const auto sampled = model.evaluate(traces[model.active()][i]);
            const double error = std::abs(sampled.overlap_us - exact.overlap_us) / exact.overlap_us;
            if (!std::isfinite(error)) {
                throw std::runtime_error("nonfinite simulation result");
            }
            if (error > worst) {
                worst = error;
                worst_k = model.active();
                worst_h = h;
                worst_exact = exact.overlap_us;
                worst_trace = sampled.overlap_us;
                worst_costs = costs;
            }
            if (exact.speedup() > peak) {
                peak = exact.speedup();
                peak_h = h;
            }
        }
        std::cout << std::setw(2) << model.active() << std::setw(8) << costs.cpu_threads
                  << std::setprecision(0) << std::setw(7) << costs.wddm_launch_us
                  << std::setw(5) << costs.wddm_sync_us << std::setw(10) << frontier.min_gpu_hits
                  << std::setw(18) << model.active() - frontier.min_gpu_hits
                  << std::setprecision(6) << std::setw(10) << frontier.strict_hit_rate
                  << std::setw(11) << frontier.balance_hit_rate
                  << std::setw(11) << frontier.tolerance_hit_rate
                  << std::setprecision(2) << std::setw(8) << peak_h
                  << std::setprecision(5) << std::setw(9) << peak << '\n';
    });
    std::cout << "\nMax relative makespan error=" << std::setprecision(6) << 100.0 * worst
              << "%  K=" << worst_k << "  h=" << worst_h << "  threads=" << worst_costs.cpu_threads
              << "  launch_us=" << worst_costs.wddm_launch_us
              << "  sync_us=" << worst_costs.wddm_sync_us
              << "  exact_us=" << worst_exact << "  simulated_us=" << worst_trace << '\n';
    return worst < 0.01;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_options(argc, argv);
        export_table(options.csv, draft_overlap::TableFormat::csv, options.export_sweep);
        export_table(options.markdown, draft_overlap::TableFormat::markdown, options.export_sweep);
        std::cout << std::fixed << std::setprecision(6);
        measure_expectations();
        const auto traces = measure_traces();
        return print_frontiers(traces) ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
