#include "../support/gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
using namespace support;

struct Event {
    cudaEvent_t handle{};
    Event() { check_cuda(cudaEventCreate(&handle)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { cudaEventDestroy(handle); }
};

double memory_peak() {
    int device = 0, clock_khz = 0, width_bits = 0;
    check_cuda(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, device));
    check_cuda(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, device));
    check_cuda(cudaDeviceGetAttribute(&width_bits, cudaDevAttrGlobalMemoryBusWidth, device));
    if (clock_khz <= 0 || width_bits <= 0) throw std::runtime_error("invalid device memory data");
    const double peak = 2.0 * clock_khz * width_bits / 8.0e6;
    std::printf("%s (sm_%d%d), theoretical peak %.2f GB/s\n",
                prop.name, prop.major, prop.minor, peak);
    return peak;
}

double measure(Problem& p, const Stream& stream) {
    std::size_t local = 0;
    check_cuda(mxfp8::query_kernel_local_bytes(p.shape.m, local));
    if (local != 0) throw std::runtime_error("kernel uses local memory");
    DeviceProblem d(p, stream);
    Event start, end;
    for (int i = 0; i < 20; ++i) d.run(stream);
    constexpr int repeats = 100;
    std::array<double, 7> samples{};
    for (auto& us : samples) {
        check_cuda(cudaEventRecord(start.handle, stream.handle));
        for (int i = 0; i < repeats; ++i) d.run(stream);
        check_cuda(cudaEventRecord(end.handle, stream.handle));
        check_cuda(cudaEventSynchronize(end.handle));
        float ms{};
        check_cuda(cudaEventElapsedTime(&ms, start.handle, end.handle));
        us = 1000.0 * ms / repeats;
    }
    const auto actual = d.y.download(stream);
    p.reference();
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!(std::abs(actual[i] - p.y[i]) < 0.0002f)) {
            throw std::runtime_error("GPU output failed CPU parity");
        }
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

} // namespace

int main() try {
    using namespace support;
    if (!select_device()) return 77;
    Stream stream;
    const double peak = memory_peak();
    std::puts("CUDA events, median of 7 batches of 100 launches, effective device bandwidth");
    std::puts(" M     N     K      us/call       GB/s    % peak");
    for (int n : target_n) {
        for (int m : bench_m) {
            Problem p({m, n, target_k});
            const double us = measure(p, stream);
            const double bw = p.gb_per_second(us);
            std::printf("%2d %5d %5d %12.3f %10.2f %8.2f\n", m, n, target_k, us, bw, 100 * bw / peak);
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
