// SPDX-License-Identifier: MIT
#include "device.cuh"
#include "../support/cuda_fixture.hpp"

namespace {
namespace rf = router_fused;
namespace dev = router_fused::device;

// The baseline materializes [M,E] twice, with independent GEMV and selection
// launches for each router. GEMV distributes the experts across many blocks.
constexpr int tile = 8;
__global__ void gemv(const float* x, const float* matrix, float* logits, int experts) {
    const int token = static_cast<int>(blockIdx.y);
    const int id = static_cast<int>(blockIdx.x) * tile + static_cast<int>(threadIdx.x) / dev::warp;
    const int lane = static_cast<int>(threadIdx.x) % dev::warp;
    const float z = dev::dot(x + token * rf::hidden, matrix + id * rf::hidden, lane);
    if (lane == 0) {
        logits[token * experts + id] = z;
    }
}

__global__ void select_rows(const float* logits, rf::Router router, int experts, int k, int stride,
                            int offset, rf::Mailbox* mapped, rf::DeviceState* state) {
    __shared__ dev::Shortlists lists;
    const int token = static_cast<int>(blockIdx.x);
    dev::select(logits + token * experts, lists, router, experts, k,
                mapped->routes + token * stride + offset, mapped, state, 2 * static_cast<int>(gridDim.x));
}

void baseline(const fixture::Gpu& gpu, const rf::Request& r, float* logits) {
    for (int peek = 0; peek < 2; ++peek) {
        const auto& router = peek ? r.peek : r.current;
        gemv<<<dim3(r.experts / tile, r.tokens), tile * dev::warp, 0, gpu.stream>>>(
            r.inputs, router.matrix, logits, r.experts);
        CUDA_CHECK(cudaGetLastError());
        select_rows<<<r.tokens, rf::max_experts, 0, gpu.stream>>>(
            logits, router, r.experts, peek ? r.k_peek : rf::current_k, rf::current_k + r.k_peek,
            peek ? rf::current_k : 0, gpu.mapped, gpu.state);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class Submit>
double measure(const fixture::Gpu& gpu, const rf::Request& request,
               const rf::Mailbox& reference, Submit submit) {
    constexpr int warmups = 10;
    constexpr int iterations = 100;
    cudaEvent_t begin{}, end{};
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    const auto first = gpu.host->acquire();
    for (auto& slot : gpu.host->routes) {
        slot = {UINT32_MAX, -1};
    }
    for (int i = 0; i < warmups; ++i) submit();
    CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    fixture::require(gpu.host->acquire() == first + warmups, "Warmup sequence mismatch");
    fixture::compare(request, reference, *gpu.host);

    CUDA_CHECK(cudaEventRecord(begin, gpu.stream));
    for (int i = 0; i < iterations; ++i) submit();
    CUDA_CHECK(cudaEventRecord(end, gpu.stream));
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    fixture::require(gpu.host->acquire() == first + warmups + iterations, "Timed sequence mismatch");
    fixture::compare(request, reference, *gpu.host);
    return ms * 1000.0 / iterations;
}
}  // namespace

int main() {
    if (!fixture::available()) return 77;
    fixture::Data data;
    data.randomize();
    fixture::Gpu gpu(data);
    auto* logits = fixture::device_buffer<float>(rf::max_tokens * rf::max_experts);
    std::puts("FP32 E=384 H=5120 K=6/8, CUDA event means in us/layer");
    std::puts("mode           M   four launches   one launch    ratio (4/1)");
    for (auto mode : {rf::ScoringMode::Softmax, rf::ScoringMode::SigmoidBias}) {
        for (int m = 1; m <= 8; ++m) {
            const auto host = data.request(m, 384, 8, mode);
            const auto r = gpu.device_request(host);
            rf::Mailbox reference{};
            fixture::require(rf::route_cpu(host, reference), "Invalid benchmark request");
            const double four = measure(gpu, r, reference, [&] { baseline(gpu, r, logits); });
            const double one = measure(gpu, r, reference, [&] {
                CUDA_CHECK(rf::launch(r, gpu.mapped, gpu.state, gpu.stream));
            });
            std::printf("%-12s  %2d    %10.2f   %10.2f         %.2fx\n",
                        mode == rf::ScoringMode::Softmax ? "softmax" : "sigmoid_bias",
                        m, four, one, four / one);
        }
    }
    CUDA_CHECK(cudaFree(logits));
    return 0;
}
