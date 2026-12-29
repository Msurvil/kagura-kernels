// SPDX-License-Identifier: MIT
#include "workload.hpp"
#include <chrono>
#include <cstdio>
#include <numeric>

int main() {
    using namespace workload;
    using Clock = std::chrono::steady_clock;
    constexpr unsigned iterations = 20;
    for (unsigned m : batches) {
        Data data(m, 128, 1024);
        const auto b = data.buffers();
        if (!gemv(data.p, b)) return 1;
        const auto start = Clock::now();
        for (unsigned i = 0; i < iterations; ++i)
            if (!gemv(data.p, b)) return 1;
        const auto seconds = std::chrono::duration<double>(Clock::now() - start).count() / iterations;
        const auto checksum = std::accumulate(data.output.begin(), data.output.end(), 0.0);
        const double ops = 2.0 * data.p.columns * static_cast<double>(data.output.size());
        std::printf("CPU mixed M=%u K=%u rows=%u cols=%u  %.2f us  %.3f GFLOP/s  checksum=%.6f\n",
                    m, data.p.top_k, data.p.rows, data.p.columns, seconds * 1e6, ops / seconds * 1e-9,
                    checksum);
    }
}
