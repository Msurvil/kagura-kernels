// SPDX-License-Identifier: MIT
#include "cuda_workload.cuh"
#include <cmath>
#include <numeric>

namespace {
using namespace workload;
struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

bool measure(unsigned m) {
    constexpr unsigned iterations = 500;
    Data data(m, 1024, 2048);
    if (!gemv(data.p, data.buffers())) return false;
    const auto expected = data.output;
    DeviceCase gpu(data);
    Event start, stop;
    DualFormatGraphRunner runner;
    check(runner.capture(data.p, gpu.buffers, gpu.stream));
    check(runner.update_slots_async(gpu.stage(data), gpu.stream));
    for (unsigned i = 0; i < 10; ++i) check(runner.replay(gpu.stream));
    check(cudaEventRecord(start.value, gpu.stream));
    for (unsigned i = 0; i < iterations; ++i) check(runner.replay(gpu.stream));
    check(cudaEventRecord(stop.value, gpu.stream));
    check(cudaEventSynchronize(stop.value));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start.value, stop.value));
    gpu.read(data);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!(std::abs(data.output[i] - expected[i]) <= 1e-3f + 1e-5f * std::abs(expected[i]))) {
            std::fprintf(stderr, "CPU/GPU mismatch at output %zu\n", i);
            return false;
        }
    }
    const auto checksum = std::accumulate(data.output.begin(), data.output.end(), 0.0);
    const auto ops = 2.0 * data.p.columns * static_cast<double>(data.output.size());
    const auto seconds = ms / (iterations * 1000.0);
    std::printf("GPU graph mixed M=%u K=%u rows=%u cols=%u  %.2f us  %.3f GFLOP/s  checksum=%.6f\n",
                m, data.p.top_k, data.p.rows, data.p.columns, seconds * 1e6,
                ops / seconds * 1e-9, checksum);
    return true;
}
} // namespace

int main() try {
    if (!workload::select_gpu()) {
        std::puts("No compatible CUDA device");
        return 77;
    }
    for (auto m : workload::batches) if (!measure(m)) return 1;
    return 0;
} catch (cudaError_t error) {
    return workload::report_error(error);
}
