// SPDX-License-Identifier: MIT
#include "device.cuh"

namespace router_fused {
namespace {

// Each block owns one complete logit vector. No device logit or Top-K buffers.
__global__ __launch_bounds__(device::threads) void fused(const Request r, Mailbox* mapped,
                                                         DeviceState* state) {
    __shared__ float x[hidden];
    __shared__ float logits[max_experts];
    __shared__ device::Shortlists lists;
    const int token = static_cast<int>(blockIdx.x);
    const bool peek = blockIdx.y != 0;
    const Router router = peek ? r.peek : r.current;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % device::warp;
    for (int i = tid; i < hidden; i += device::threads) {
        x[i] = r.inputs[token * hidden + i];
    }
    __syncthreads();
    for (int id = tid / device::warp; id < r.experts; id += device::threads / device::warp) {
        const float sum = device::dot(x, router.matrix + id * hidden, lane);
        if (lane == 0) {
            logits[id] = sum;
        }
    }
    __syncthreads();
    const int offset = token * (current_k + r.k_peek) + (peek ? current_k : 0);
    device::select(logits, lists, router, r.experts, peek ? r.k_peek : current_k,
                   mapped->routes + offset, mapped, state, 2 * r.tokens);
}

}  // namespace

cudaError_t launch(const Request& r, Mailbox* mapped, DeviceState* state, cudaStream_t stream) noexcept {
    if (!valid(r) || !mapped || !state) {
        return cudaErrorInvalidValue;
    }
    fused<<<dim3(r.tokens, 2), device::threads, 0, stream>>>(r, mapped, state);
    return cudaGetLastError();
}

cudaError_t kernel_attributes(cudaFuncAttributes& attributes) noexcept {
    return cudaFuncGetAttributes(&attributes, fused);
}

}  // namespace router_fused
