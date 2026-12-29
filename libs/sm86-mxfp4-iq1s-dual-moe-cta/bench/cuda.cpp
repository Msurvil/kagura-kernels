#include "common.hpp"
#include "../tests/device.hpp"

namespace {

using gpu::check;

struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

void measure(dual_moe::Shape shape, cudaStream_t stream) {
    constexpr int repetitions = 20;
    fixture::Data host(shape);
    gpu::DeviceData device(host, stream);
    Event start, stop;
    for (int i = 0; i < 5; ++i) {
        check(dual_moe::gemv_cuda(device.batch, stream));
    }
    check(cudaStreamSynchronize(stream));
    std::array<double, 9> seconds;
    for (double& sample : seconds) {
        check(cudaEventRecord(start.handle, stream));
        for (int i = 0; i < repetitions; ++i) {
            check(dual_moe::gemv_cuda(device.batch, stream));
        }
        check(cudaEventRecord(stop.handle, stream));
        check(cudaEventSynchronize(stop.handle));
        float elapsed_ms = 0;
        check(cudaEventElapsedTime(&elapsed_ms, start.handle, stop.handle));
        if (!(elapsed_ms > 0)) {
            throw std::runtime_error("no elapsed device time");
        }
        sample = double(elapsed_ms) * 1e-3 / repetitions;
    }
    std::sort(seconds.begin(), seconds.end());
    benchmark::report(shape, seconds[seconds.size() / 2]);
}

} // namespace

int main() try {
    if (!gpu::available()) {
        return 77;
    }
    gpu::Stream stream;
    std::puts("CUDA events, median of 9 samples of 20 launches, effective HBM GB/s");
    for (auto shape : benchmark::cases(8)) {
        measure(shape, stream.handle);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "CUDA benchmark failed: %s\n", e.what());
    return 1;
}
