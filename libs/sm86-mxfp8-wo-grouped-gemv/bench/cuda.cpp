// SPDX-License-Identifier: MIT
#include "report.hpp"
#include "../tests/device.hpp"

namespace {

struct Event {
    cudaEvent_t handle{};
    Event() { test::check(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

} // namespace

int main() try {
    using test::check;
    if (!test::select_device()) {
        return 77;
    }
    check(mxfp8::check_cuda_resources());
    Event start, stop;
    bench::header();
    for (int m = 1; m <= 8; ++m) {
        test::Data host({m});
        host.randomize();
        test::DeviceData device(host);
        const auto stream = device.stream.handle;
        device.launch(true);
        const auto expected = device.download();
        check(cudaMemsetAsync(device.p.y, 0xff, host.y.size() * sizeof(float), stream));
        device.launch(false);
        bench::verify(expected, device.download());
        for (int warmup = 0; warmup < 10; ++warmup) {
            device.launch(true);
            device.launch(false);
        }
        bench::report(host.shape, [&](bool fused) {
            constexpr int iterations = 20;
            check(cudaEventRecord(start.handle, stream));
            for (int i = 0; i < iterations; ++i) {
                device.launch(fused);
            }
            check(cudaEventRecord(stop.handle, stream));
            check(cudaEventSynchronize(stop.handle));
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, start.handle, stop.handle));
            return 1000.0 * ms / iterations;
        });
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
