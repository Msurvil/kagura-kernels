// SPDX-License-Identifier: MIT
#include "device_fixture.hpp"

#include <array>
#include <numeric>

namespace {
using namespace device_fixture;

double peak_bandwidth() {
    int device = 0, clock_khz = 0, bus_bits = 0;
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device));
    check_cuda(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device));
    check(clock_khz > 0 && bus_bits > 0, "missing device memory clock or bus width");
    return 2.0 * clock_khz * (bus_bits / 8.0) / 1e6;
}

double median_us(DeviceSample& d) {
    constexpr int repeats = 50;
    cudaEvent_t start{}, stop{};
    check_cuda(cudaEventCreate(&start));
    check_cuda(cudaEventCreate(&stop));
    for (int i = 0; i < 10; ++i) d.run();
    std::array<double, 7> times{};
    for (double& us : times) {
        check_cuda(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i) d.run();
        check_cuda(cudaEventRecord(stop));
        check_cuda(cudaEventSynchronize(stop));
        float ms = 0;
        check_cuda(cudaEventElapsedTime(&ms, start, stop));
        us = 1000.0 * ms / repeats;
    }
    check_cuda(cudaEventDestroy(start));
    check_cuda(cudaEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}
} // namespace

int main() try {
    using namespace device_fixture;
    if (!select_device()) {
        std::puts("CUDA benchmark requires a compatible GPU (sm_86 or newer) and driver");
        return 77;
    }
    int device = 0;
    cudaDeviceProp properties{};
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaGetDeviceProperties(&properties, device));
    const double peak = peak_bandwidth();
    std::printf("%s peak=%.1f GB/s M=%d heads=%d splits=%d block=%d\n",
                properties.name, peak, bench_plan.rows, bench_plan.heads,
                bench_plan.splits, bench_plan.block_size);
    std::puts("Effective bandwidth counts each selected KV row once. No hardware counters.");
    std::puts("seq_len  top_k   median_us   unique_KV_GB/s  %peak    checksum  max_abs_err");
    for (int n : lengths) {
        Sample a(bench_plan, {n, max_top_k});
        DeviceSample d(a);
        for (int k : {0, max_top_k}) {
            a.m.top_k = k;
            d.meta.upload(&a.m, 1);
            const double us = median_us(d);
            d.read(a);
            const auto bytes = cache_bytes(a) / n * (k ? k : n);
            const double gbps = static_cast<double>(bytes) / (1e3 * us);
            const double sum = std::accumulate(a.out.begin(), a.out.end(), 0.0);
            check(std::isfinite(sum), "non-finite checksum");
            const float error = max_error(a.out, a.oracle());
            std::printf("%7d %6d %11.3f %16.3f %6.2f %11.5f %12.6g\n",
                        n, k, us, gbps, 100 * gbps / peak, sum, error);
            check(error < 2e-2f, "FP32 benchmark parity failed");
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
