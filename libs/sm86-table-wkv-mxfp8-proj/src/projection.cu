// SPDX-License-Identifier: MIT
#include <wkv/cuda.hpp>

#include "math.hpp"
#include "validation.hpp"

#include <cuda/atomic>
#include <cuda_runtime.h>

namespace wkv::gpu {
namespace {

constexpr int threads = 256;
constexpr int warps = threads / 32;
constexpr int packs = input_size / 16;
static_assert(sizeof(uint4) == 16 && input_size % 32 == 0);
static_assert(hidden_size % threads == 0 && input_size % threads == 0);

__constant__ Tables device_tables = tables;

struct SharedTables {
    float values[256];
    float scales[256];

    __device__ void load() {
        const int t = threadIdx.x;
        values[t] = device_tables.values[t];
        scales[t] = device_tables.scales[t];
    }
};

struct Args {
    const uint4* codes;
    const std::uint8_t* scales;
    const float* input;
    const float* gate;
    const float* residual;
    float* output;
    float epsilon;
};

Args args(const Request& r) {
    return {reinterpret_cast<const uint4*>(r.weights.codes.data()), r.weights.scales.data(),
            r.input.data(), r.gate.data(), r.residual.data(), r.output.data(), r.epsilon};
}

__device__ __forceinline__ unsigned word(uint4 v, int n) {
    return n == 0 ? v.x : n == 1 ? v.y : n == 2 ? v.z : v.w;
}

__device__ __forceinline__ float sum_tree(float sum, int width = 32) {
    for (int stride = width / 2; stride; stride >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, stride);
    return sum;
}

// One CTA owns a complete projected token. Use precisely the CPU reduction tree.
__device__ __forceinline__ void finish(Args a, int token) {
    __shared__ float sums[warps];
    const int t = threadIdx.x;
    const int start = token * hidden_size;
    float ss = 0.0f;
    for (int i = t; i < hidden_size; i += threads) {
        const float x = a.output[start + i];
        ss = detail::madd(x, x, ss);
    }
    ss = sum_tree(ss);
    if (t % 32 == 0) sums[t / 32] = ss;
    __syncthreads();
    if (t < 32) {
        const float total = sum_tree(t < warps ? sums[t] : 0.0f, warps);
        if (t == 0) sums[0] = detail::inverse_rms(total, a.epsilon);
    }
    __syncthreads();
    const float inv = sums[0];
    for (int i = t; i < hidden_size; i += threads) {
        const int k = start + i;
        a.output[k] = detail::blend(a.output[k], inv, a.gate[k], a.residual[k]);
    }
    __syncthreads();  // Protect sums when finishing more than one token.
}

template<int M>
__global__ void fused_kernel(Args a, unsigned* counter) {
    __shared__ SharedTables lut;
    // One padding float per pack avoids stride-16 bank conflicts across lanes.
    __shared__ float x[M][packs][17];
    __shared__ bool last;
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int h = blockIdx.x * warps + t / 32;
    lut.load();
    for (int i = t; i < M * input_size; i += threads)
        x[i / input_size][(i % input_size) / 16][i % 16] = a.input[i];
    __syncthreads();

    // A warp reads 32 adjacent uint4s at a time (16 in the final tile).
    // Share each lookup and dequantized coefficient across all M tokens.
    float dot[M]{};
    #pragma unroll 1
    for (int pack = lane; pack < packs; pack += 32) {
        const uint4 v = a.codes[h * packs + pack];
        const float scale = lut.scales[a.scales[h * blocks_per_row + pack / 2]];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned code = (word(v, j / 4) >> (8 * (j % 4))) & 255u;
            const float w = lut.values[code] * scale;
            #pragma unroll
            for (int m = 0; m < M; ++m)
                dot[m] = detail::madd(w, x[m][pack][j], dot[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float y = sum_tree(dot[m]);
        if (lane == 0) a.output[m * hidden_size + h] = y;
    }

    // Publish all warp stores before the device-scope release. Each RMW
    // acquires its predecessor, so the last CTA sees the entire projection.
    // No CTA spins or depends on simultaneous residency of the grid.
    __syncthreads();
    if (t == 0) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(*counter);
        last = count.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
        if (last) count.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (last) {
        #pragma unroll 1
        for (int m = 0; m < M; ++m) finish(a, m);
    }
}

__global__ void dequant_kernel(Args a, float* expanded) {
    __shared__ SharedTables lut;
    lut.load();
    __syncthreads();
    const int i = blockIdx.x * threads + threadIdx.x;
    const int h = i / packs;
    const int pack = i % packs;
    const uint4 v = a.codes[i];
    const float scale = lut.scales[a.scales[i / 2]];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned code = (word(v, j / 4) >> (8 * (j % 4))) & 255u;
        // Transpose the FP32 scratch to [H, 16, 80] for contiguous
        // writes here and contiguous reads by neighboring GEMV lanes.
        expanded[(h * 16 + j) * packs + pack] = lut.values[code] * scale;
    }
}

__global__ void gemv_kernel(Args a, const float* expanded) {
    const int lane = threadIdx.x % 32;
    const int h = blockIdx.x * warps + threadIdx.x / 32;
    const int m = blockIdx.y;
    __shared__ float x[packs][17];
    for (int i = threadIdx.x; i < input_size; i += threads)
        x[i / 16][i % 16] = a.input[m * input_size + i];
    __syncthreads();
    float sum = 0.0f;
    for (int pack = lane; pack < packs; pack += 32) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float w = expanded[(h * 16 + j) * packs + pack];
            sum = detail::madd(w, x[pack][j], sum);
        }
    }
    sum = sum_tree(sum);
    if (lane == 0) a.output[m * hidden_size + h] = sum;
}

__global__ void gate_kernel(Args a) {
    finish(a, blockIdx.x);
}

bool aligned(const Request& r) {
    return reinterpret_cast<std::uintptr_t>(r.weights.codes.data()) % alignof(uint4) == 0;
}

template<class Kernel>
cudaError_t check(Kernel kernel) {
    cudaFuncAttributes attr{};
    const auto status = cudaFuncGetAttributes(&attr, kernel);
    if (status != cudaSuccess) return status;
    return attr.localSizeBytes == 0 ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

using FusedKernel = void (*)(Args, unsigned*);
constexpr FusedKernel kernels[] = {fused_kernel<1>, fused_kernel<2>, fused_kernel<3>, fused_kernel<4>,
                                   fused_kernel<5>, fused_kernel<6>, fused_kernel<7>, fused_kernel<8>};
static_assert(sizeof(kernels) / sizeof(kernels[0]) == max_tokens);

}  // namespace

cudaError_t verify_no_local_memory() noexcept {
    for (auto kernel : kernels) {
        if (auto status = check(kernel); status != cudaSuccess) return status;
    }
    if (auto status = check(dequant_kernel); status != cudaSuccess) return status;
    if (auto status = check(gemv_kernel); status != cudaSuccess) return status;
    return check(gate_kernel);
}

cudaError_t fused(const Request& r, std::span<unsigned> counter, cudaStream_t stream) noexcept {
    if (detail::validate_workspace(r, counter, 1) != Status::success || !aligned(r))
        return cudaErrorInvalidValue;
    auto params = args(r);
    unsigned* address = counter.data();
    void* arguments[] = {&params, &address};
    return cudaLaunchKernel(kernels[r.tokens - 1], dim3(hidden_size / warps), dim3(threads),
                            arguments, 0, stream);
}

cudaError_t separate(const Request& r, std::span<float> expanded, cudaStream_t stream) noexcept {
    if (detail::validate_workspace(r, expanded, weight_count) != Status::success || !aligned(r))
        return cudaErrorInvalidValue;
    const auto params = args(r);
    dequant_kernel<<<weight_count / (16 * threads), threads, 0, stream>>>(params, expanded.data());
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    gemv_kernel<<<dim3(hidden_size / warps, r.tokens), threads, 0, stream>>>(params, expanded.data());
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    gate_kernel<<<r.tokens, threads, 0, stream>>>(params);
    return cudaGetLastError();
}

}  // namespace wkv::gpu
