// SPDX-License-Identifier: MIT
#include "workload.hpp"
#include "../support/device.hpp"

int main() {
    using device::require;
    if (!device::available()) return 77;
    require(spec_verify::check_kernels());
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    require(cudaEventCreate(&begin));
    require(cudaEventCreate(&end));

    bench::run_all([&](bench::Workload& w) {
        device::Fixture gpu(w.batch);
        const auto run = [&] { require(spec_verify::launch(gpu.batch, stream)); };
        for (int i = 0; i < 5; ++i) run();
        constexpr int iterations = 50;
        std::array<double, bench::groups> times{};
        for (auto& t : times) {
            require(cudaEventRecord(begin, stream));
            for (int i = 0; i < iterations; ++i) run();
            require(cudaEventRecord(end, stream));
            require(cudaEventSynchronize(end));
            float ms = 0;
            require(cudaEventElapsedTime(&ms, begin, end));
            t = ms * 1000.0 / iterations;
        }
        gpu.read(w.results.data());
        w.report(times);
    });

    require(cudaEventDestroy(end));
    require(cudaEventDestroy(begin));
    require(cudaStreamDestroy(stream));
}
