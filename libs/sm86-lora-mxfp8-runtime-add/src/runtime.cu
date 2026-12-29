#include "sm86_lora/cuda.hpp"

#include <cuda_runtime.h>

namespace sm86_lora {
namespace {

constexpr int threads = 256;
constexpr int warps = threads / 32;
static_assert(K % threads == 0 && max_batch <= warps && block_size == 32);

__device__ __forceinline__ float e4m3(unsigned code) {
    const unsigned mag = code & 127U;
    unsigned bits = (120U << 23) + (mag << 20);
    if (mag < 8) bits = __float_as_uint(static_cast<float>(mag) * 0x1p-9f);
    if (mag == 127) bits = 0x7fc00000U;
    return __uint_as_float(bits | ((code & 128U) << 24));
}

__device__ __forceinline__ float e8m0(unsigned code) {
    const unsigned bits = code == 0 ? 0x00400000U : code << 23;
    return __uint_as_float(code == 255 ? 0x7fc00000U : bits);
}

__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int stride = 16; stride; stride >>= 1)
        value += __shfl_down_sync(0xffffffffU, value, stride);
    return value;
}

__global__ void update(Adapter* device, Adapter next) {
    *device = next;
}

// Fixed grid across adapter swaps. Inactive ranks exit before touching A or
// scratch. One CTA reduces a row of A against one input.
__global__ void project(const float* x, const Adapter* device, float* projected) {
    const int r = blockIdx.x;
    if (r >= device->rank || device->scale == 0.0f) return;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* a = device->a + r * K;
    float sum = 0.0f;
    #pragma unroll
    for (int k = tid; k < K; k += threads)
        sum = fmaf(x[m * K + k], a[k], sum);

    __shared__ float partial[warps];
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = warp_sum(lane < warps ? partial[lane] : 0.0f);
        if (lane == 0) projected[m * max_rank + r] = sum;
    }
}

// A CTA streams one weight row once for the entire batch. Each warp reads a
// contiguous group of 32 bytes and shares its exponent. Compile-time M keeps
// the per-input accumulators in registers.
template<int M>
__global__ void fused(Layer layer, const Adapter* device, const float* projected) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float sums[M]{};
    #pragma unroll 2
    for (int k = tid; k < K; k += threads) {
        const float scale = e8m0(layer.scales[n * blocks_per_row + k / block_size]);
        const float w = e4m3(layer.weights[n * K + k]) * scale;
        #pragma unroll
        for (int m = 0; m < M; ++m)
            sums[m] = fmaf(layer.x[m * K + k], w, sums[m]);
    }

    __shared__ float partial[M][warps];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float sum = warp_sum(sums[m]);
        if (lane == 0) partial[m][warp] = sum;
    }
    __syncthreads();

    // One full warp per output combines both reductions before the only store.
    if (warp < M) {
        const int m = warp;
        float y = warp_sum(lane < warps ? partial[m][lane] : 0.0f);
        if (device && device->rank && device->scale != 0.0f) {
            const int rank = device->rank;
            const float* b = device->b + n * rank;
            float delta = 0.0f;
            for (int r = lane; r < rank; r += 32)
                delta = fmaf(projected[m * max_rank + r], b[r], delta);
            y = fmaf(device->scale, warp_sum(delta), y);
        }
        if (lane == 0) layer.y[m * N + n] = y;
    }
}

template<class Kernel>
cudaError_t check_kernel(Kernel kernel) noexcept {
    cudaFuncAttributes attributes{};
    const cudaError_t status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) return status;
    return attributes.localSizeBytes == 0 ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

template<int M>
cudaError_t check_fused() noexcept {
    const cudaError_t status = check_kernel(fused<M>);
    if (status != cudaSuccess) return status;
    if constexpr (M < max_batch) return check_fused<M + 1>();
    return cudaSuccess;
}

} // namespace

cudaError_t check_local_memory() noexcept {
    cudaError_t status = check_kernel(update);
    if (status != cudaSuccess) return status;
    status = check_kernel(project);
    if (status != cudaSuccess) return status;
    return check_fused<1>();
}

cudaError_t set_adapter_async(Adapter* device, Adapter next, cudaStream_t stream) noexcept {
    if (!device || !valid(next)) return cudaErrorInvalidValue;
    update<<<1, 1, 0, stream>>>(device, next);
    return cudaGetLastError();
}

cudaError_t run_async(Layer layer, const Adapter* device, float* workspace,
                      cudaStream_t stream) noexcept {
    if (!valid(layer) || (device && !workspace)) return cudaErrorInvalidValue;
    if (device) {
        project<<<dim3(max_rank, layer.m), threads, 0, stream>>>(layer.x, device, workspace);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    switch (layer.m) {
    case 1: fused<1><<<N, threads, 0, stream>>>(layer, device, workspace); break;
    case 2: fused<2><<<N, threads, 0, stream>>>(layer, device, workspace); break;
    case 3: fused<3><<<N, threads, 0, stream>>>(layer, device, workspace); break;
    case 4: fused<4><<<N, threads, 0, stream>>>(layer, device, workspace); break;
    case 5: fused<5><<<N, threads, 0, stream>>>(layer, device, workspace); break;
    case 6: fused<6><<<N, threads, 0, stream>>>(layer, device, workspace); break;
    case 7: fused<7><<<N, threads, 0, stream>>>(layer, device, workspace); break;
    case 8: fused<8><<<N, threads, 0, stream>>>(layer, device, workspace); break;
    }
    return cudaGetLastError();
}

} // namespace sm86_lora
