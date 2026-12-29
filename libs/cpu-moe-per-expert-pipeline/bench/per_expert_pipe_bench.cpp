#include "synthetic.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace {

constexpr moe::Shape shape{2, 256, 256, 64, 32};
constexpr std::size_t timed_rounds = 501;
constexpr std::size_t profiled_rounds = 201;
constexpr auto baseline = moe::Schedule::two_barrier;
constexpr auto pipeline = moe::Schedule::per_expert;

struct Samples {
    std::array<double, timed_rounds> latency_us{};
    std::uint64_t total_wait_ns = 0;

    double batches_per_second() const {
        return 1e6 * timed_rounds / std::accumulate(latency_us.begin(), latency_us.end(), 0.0);
    }

    double mean_wait_us(unsigned workers) const {
        return static_cast<double>(total_wait_ns) / (1000.0 * profiled_rounds * workers);
    }
};

template<std::size_t N>
double median(std::array<double, N>& samples) {
    auto center = samples.begin() + N / 2;
    std::nth_element(samples.begin(), center, samples.end());
    return *center;
}

void benchmark(unsigned workers, bool skewed) {
    std::array<unsigned, 8> widths{};
    widths.fill(256);
    if (skewed) {
        widths[0] = 2048;
    }
    synthetic::Data data(shape, widths);
    moe::Projections projections(shape, data.views);
    const auto work = projections.work();
    moe::Pool pool(workers);

    data.poison();
    pool.run(work, baseline);
    const auto reference = data.bits();
    data.poison();
    pool.run(work, pipeline);
    if (data.bits() != reference) {
        throw std::runtime_error("baseline and pipeline results differ");
    }

    for (unsigned i = 0; i < 20; ++i) {
        pool.run(work, baseline);
        pool.run(work, pipeline);
    }

    // Alternate order to balance cache state and clock drift. Do not read
    // worker clocks during the latency and throughput measurements.
    Samples samples[2];
    for (std::size_t i = 0; i < timed_rounds + profiled_rounds; ++i) {
        for (unsigned j = 0; j < 2; ++j) {
            const auto index = (i + j) % 2;
            const auto mode = index == 0 ? baseline : pipeline;
            if (i < timed_rounds) {
                using namespace std::chrono;
                const auto start = steady_clock::now();
                pool.run(work, mode);
                samples[index].latency_us[i] = duration<double, std::micro>(
                    steady_clock::now() - start).count();
            } else {
                moe::RoundStats stats{};
                pool.run(work, mode, &stats);
                samples[index].total_wait_ns += stats.dependency_wait_ns;
            }
        }
    }

    const double base_us = ::median(samples[0].latency_us);
    const double pipe_us = ::median(samples[1].latency_us);
    const double base_wait = samples[0].mean_wait_us(workers);
    const double pipe_wait = samples[1].mean_wait_us(workers);
    std::printf("%-7s %2u  %-9s %9.2f %9.2f %7.3fx  %8.0f %8.0f  %8.2f %8.2f ",
                skewed ? "skewed" : "uniform", workers,
                projections.uses_avx2() ? "AVX2/FMA" : "scalar",
                base_us, pipe_us, base_us / pipe_us,
                samples[0].batches_per_second(), samples[1].batches_per_second(),
                base_wait, pipe_wait);
    if (base_wait > 0) {
        std::printf("%8.1f%%\n", 100.0 * (1.0 - pipe_wait / base_wait));
    } else {
        std::puts("      n/a");
    }
}

} // namespace

int main() {
    std::printf("K=8 M=2 H=256 O=256 N1=4 N2=8 CPUs=%u\n", std::thread::hardware_concurrency());
    std::printf("Median wall us, batches/s, mean dependency wait us/worker, barrier wait reduction"
                " (%zu timed + %zu profiled rounds per schedule)\n", timed_rounds, profiled_rounds);
    std::puts("cost     T  kernel      base_us   pipe_us  speedup   base/s   pipe/s  base_wait pipe_wait  saved");
    for (bool skewed : {false, true}) {
        for (unsigned workers : {2, 4, 8, 12}) {
            ::benchmark(workers, skewed);
        }
    }
}
