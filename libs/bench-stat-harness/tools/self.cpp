#include <bench_stat/bench_stat.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

bench_stat::Report run_kernels(const bench_stat::BenchRunner& runner, int steps) {
    double value = 1;
    bench_stat::Report report;
    report.push_back(runner.run("sqrt control", [&] {
        value = std::sqrt(value + 2.5);
        return value;
    }));
    value = 1;
    report.push_back(runner.run("weighted sum", [&] {
        for (int i = 0; i < steps; ++i) value = 0.9999 * value + 1.0;
        return value;
    }));
    return report;
}

void save(const char* path, const bench_stat::Report& report) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << bench_stat::to_json(report) << '\n';
    file.close();
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && argc != 3) {
        std::cerr << "Usage: bench_stat_self [BEFORE.json AFTER.json]\n";
        return 2;
    }
    const bench_stat::BenchRunner runner;
    const auto overhead = runner.run("empty loop with barrier", [] { bench_stat::do_not_optimize(0u); });
    const auto before = run_kernels(runner, 16);
    const auto after = run_kernels(runner, 24);
    std::cout << "## Runner overhead\n\n" << bench_stat::to_markdown(bench_stat::Report{overhead})
              << "\n## Synthetic kernels (16 to 24 weighted updates)\n\n"
              << bench_stat::to_markdown(bench_stat::compare_reports(before, after));
    if (argc == 3) {
        save(argv[1], before);
        save(argv[2], after);
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "bench_stat_self: " << error.what() << '\n';
    return 2;
}
