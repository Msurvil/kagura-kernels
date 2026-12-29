// SPDX-License-Identifier: MIT
#include "problem.hpp"
#include "../support/device.hpp"

#include <algorithm>

namespace {

template<class Run>
double median_us(Run run) {
    cudaEvent_t start{}, end{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    std::array<double, 7> times{};
    constexpr int repeats = 20;
    for (int i = 0; i < 5; ++i) run();
    for (auto& t : times) {
        CUDA_CHECK(cudaEventRecord(start, nullptr));
        for (int i = 0; i < repeats; ++i) run();
        CUDA_CHECK(cudaEventRecord(end, nullptr));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
        t = 1000.0 * ms / repeats;
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

}  // namespace

int main() {
    if (!support::select_device()) {
        std::puts("Requires an sm_86-compatible GPU such as an RTX 3090.");
        return 77;
    }
    using namespace mxfp8;
    constexpr int n = 4096, k = 4096;
    std::puts("CUDA event median of 7 x 20 launches, effective weight bandwidth");
    const bench::Problem problem(n, k);
    support::Buffer<BFloat16> x(problem.x.size()), plain(problem.dense.size());
    support::Buffer<BlockMXFP8> w(problem.w.size());
    support::Buffer<float> y(128 * n);
    x.upload(problem.x);
    plain.upload(problem.dense);
    w.upload(problem.w);
    for (int m : {1, 4, 8, 128}) {
        std::vector<float> a(m * n), b(m * n);
        const auto bf_us = median_us([&] {
            CUDA_CHECK(mxfp8::cuda::gemm_bf16(x.get(), plain.get(), y.get(), m, n, k));
        });
        y.download(a);
        CUDA_CHECK(cudaMemset(y.get(), 0xff, b.size() * sizeof(float)));
        const auto mx_us = median_us([&] {
            CUDA_CHECK(mxfp8::cuda::gemm(x.get(), w.get(), y.get(), m, n, k));
        });
        y.download(b);
        problem.report(m, bf_us, mx_us, a, b);
    }
}
