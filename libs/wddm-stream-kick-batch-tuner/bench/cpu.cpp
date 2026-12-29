#include "report.hpp"
#include "wddm/simulator.hpp"
#include "wddm/workload.hpp"

#include <chrono>
#include <vector>

using namespace wddm;
using Clock = std::chrono::steady_clock;

static void measure_reference() {
    std::vector<float> data(65'536);
    std::array<Nanoseconds, 9> samples{};
    for (auto& sample : samples) {
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = input_value(i);
        const auto start = Clock::now();
        reference(data);
        const auto stop = Clock::now();
        sample = static_cast<Nanoseconds>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count());
        for (std::size_t i = 0; i < data.size(); ++i) {
            if (data[i] != input_value(i) + 820.0f / 4096.0f)
                throw std::runtime_error("reference check failed");
        }
    }
    const auto ns = bench::median(samples);
    const double bytes = 2.0 * sizeof(float) * static_cast<double>(data.size()) * layer_count;
    std::cout << "Measured CPU reference (65536 floats, 40 layers) " << ns << " ns, "
              << bytes / static_cast<double>(ns) << " logical GB/s\n";
}

int main(int argc, char** argv) try {
    if (argc > 3) throw std::invalid_argument("usage: wddm_cpu_bench [kernel_ns] [sweeps]");
    const auto duration = argc > 1 ? bench::argument(argv[1]) : 2'500;
    const auto sweeps = argc > 2 ? bench::argument(argv[2]) : 5'000;
    std::array<Nanoseconds, layer_count> work{};
    work.fill(duration);
    Tuner tuner;
    std::cout << "Simulated WDDM, 40 layers at " << duration << " ns per layer\n";
    bench::header(false);
    for (auto plan : plans) {
        const auto sample = simulate(plan, {}, work).time;
        tuner.observe(plan, sample.wall_ns);
        bench::row(plan, sample);
    }
    bench::report(tuner);

    std::uint64_t checksum = 0;
    std::array<double, 9> ns_per_sweep{};
    for (auto& ns : ns_per_sweep) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < sweeps; ++i) {
            for (auto plan : plans) {
                const auto sample = simulate(plan, {}, work).time;
                tuner.observe(plan, sample.wall_ns);
                checksum += sample.polls + sample.gpu.idle_ns;
            }
            checksum += tuner.best()->median_wall_ns;
        }
        const auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start);
        ns = elapsed.count() / static_cast<double>(sweeps);
    }
    std::cout << "Measured CPU time per 12-plan sweep incl. tuning "
              << bench::median(ns_per_sweep) << " ns (checksum " << checksum << ")\n";
    measure_reference();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
