// SPDX-License-Identifier: MIT
#include "fixture.hpp"

#include <array>
#include <chrono>
#include <numeric>

int main() try {
    using namespace fixture;
    using Clock = std::chrono::steady_clock;
    std::printf("CPU single-thread FP8 decode M=%d heads=%d splits=%d block=%d\n",
                bench_plan.rows, bench_plan.heads, bench_plan.splits, bench_plan.block_size);
    std::puts("seq_len  top_k  median_ms  unique_KV_GB/s    checksum");
    for (int n : lengths) {
        Sample a(bench_plan, {n, max_top_k});
        for (int k : {0, max_top_k}) {
            a.m.top_k = k;
            a.run();
            std::array<double, 3> times{};
            for (double& ms : times) {
                const auto start = Clock::now();
                a.run();
                ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }
            std::sort(times.begin(), times.end());
            const double ms = times[times.size() / 2];
            const auto bytes = cache_bytes(a) / n * (k ? k : n);
            const double sum = std::accumulate(a.out.begin(), a.out.end(), 0.0);
            check(std::isfinite(sum), "non-finite checksum");
            std::printf("%7d %6d %10.3f %15.4f %11.5f\n", n, k, ms,
                        static_cast<double>(bytes) / (1e6 * ms), sum);
            std::fflush(stdout);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
