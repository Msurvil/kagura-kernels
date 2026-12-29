// SPDX-License-Identifier: MIT
#include "../tests/device.hpp"
#include "metrics.hpp"

int main() try {
    using sample::check;
    if (!sample::select_device()) return 77;
    check(wkv::gpu::verify_no_local_memory());
    sample::Data data;
    data.generate();
    sample::Device device;
    device.upload(data);
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    constexpr int repeats = 25;
    constexpr int samples = 15;
    std::printf("CUDA events, median of %d batches of %d, five warmups per path\n", samples, repeats);
    bench::header();
    for (int m = 1; m <= wkv::max_tokens; ++m) {
        auto host = data.view(m);
        if (wkv::reference(host) != wkv::Status::success) return 1;
        const auto r = device.view(m);
        for (bool split : {false, true}) {
            device.clear();
            for (int i = 0; i < 5; ++i) device.launch(r, split);
            device.compare(host.output);
        }
        std::vector<double> times[2];
        for (int i = 0; i < samples; ++i) {
            for (bool split : {bool(i % 2), !bool(i % 2)}) {
                check(cudaEventRecord(start, device.stream));
                for (int j = 0; j < repeats; ++j) device.launch(r, split);
                check(cudaEventRecord(stop, device.stream));
                check(cudaEventSynchronize(stop));
                float ms = 0;
                check(cudaEventElapsedTime(&ms, start, stop));
                times[split].push_back(1000.0 * ms / repeats);
            }
        }
        bench::report(m, bench::median(times[0]), bench::median(times[1]));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "CUDA benchmark failed: %s\n", e.what());
    return 1;
}
