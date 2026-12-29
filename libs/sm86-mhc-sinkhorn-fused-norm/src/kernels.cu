// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include <initializer_list>
#include <mhc/cuda.hpp>

#include "detail.hpp"

namespace mhc::cuda {
namespace {

using detail::threads;
using PreIO = Pre<BFloat16>;
using PostIO = Post<BFloat16>;

__device__ __forceinline__ float load(const BFloat16& v) {
    return __uint_as_float(static_cast<unsigned>(v.bits) << 16);
}

__device__ __forceinline__ void store(BFloat16& dst, float x) {
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(dst.bits) : "f"(x));
}

// Lower half warp, lane = 4 * row + column. XOR 1,2 stays in a
// row and XOR 4,8 stays in a column. No lane owns an array.
constexpr unsigned half_warp = 0xffffU;

template<int Stride>
__device__ __forceinline__ float sum4(float v) {
    v += __shfl_xor_sync(half_warp, v, Stride);
    return v + __shfl_xor_sync(half_warp, v, 2 * Stride);
}

__device__ __forceinline__ void project(float logit, int iters, Matrix<float>* out) {
    float top = fmaxf(logit, __shfl_xor_sync(half_warp, logit, 1));
    top = fmaxf(top, __shfl_xor_sync(half_warp, top, 2));
    float v = detail::shifted_exp(logit - top);
    for (int k = 0; k < iters; ++k) {
        v /= sum4<1>(v);
        const float col = sum4<4>(v);
        v = col > 0.f ? v / col : 0.25f;
    }
    const float row = sum4<1>(v);
    const float deficit = fmaxf(1.f - row, 0.f);
    const float total = sum4<4>(deficit);
    if (total > 1e-6f) {
        const float removed = v * (row > 1.f ? (row - 1.f) / row : 0.f);
        v = (v - removed) + (deficit / total) * sum4<4>(removed);
    }
    out->data[threadIdx.x] = v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffffU, v, d);
    return v;
}

__device__ __forceinline__ float inverse_rms(Config c, float partial) {
    __shared__ float sums[threads / 32];
    const int t = threadIdx.x;
    partial = warp_sum(partial);
    if (t % 32 == 0) sums[t / 32] = partial;
    __syncthreads();
    if (t < 32) {
        const float total = warp_sum(t < threads / 32 ? sums[t] : 0.f);
        if (t == 0) sums[0] = 1.f / sqrtf(total / float(c.h) + c.eps);
    }
    __syncthreads();
    return sums[0];
}

__device__ __forceinline__ float collapse(const BFloat16* x, int h, const float* a) {
    return detail::dot(a, load(x[0]), load(x[h]), load(x[2 * h]), load(x[3 * h]));
}

// One extra block projects the layer's matrix concurrently with M token
// blocks. The next launch is the only required grid-wide ordering point.
__global__ void mhc_sinkhorn_pre_rmsnorm_kernel(
    Config c, const __grid_constant__ Layer<float> layer, PreIO io) {
    if (int(blockIdx.x) == c.m) {
        if (threadIdx.x < 16)
            project(layer.logits.data[threadIdx.x], c.sinkhorn_iters, io.h_res);
        return;
    }
    extern __shared__ float row[];
    const int start = int(blockIdx.x) * c.h;
    float partial = 0.f;
    for (int j = threadIdx.x; j < c.h; j += threads) {
        const float v = collapse(io.x + 4 * start + j, c.h, layer.alpha_pre);
        row[j] = v;
        partial += v * v;
    }
    const float scale = inverse_rms(c, partial);
    for (int j = threadIdx.x; j < c.h; j += threads)
        store(io.normalized[start + j], (row[j] * scale) * load(io.weight[j]));
}

// Load the four streams exactly once. The split variant materializes only
// the mix, while the fused variant writes the final BF16 result directly.
template<bool Fused>
__global__ void mhc_post_expand_residual_kernel(
    Config c, const __grid_constant__ Layer<float> layer, PostIO io, float* mixed) {
    const int j = int(blockIdx.x) * threads + int(threadIdx.x);
    if (j >= c.h) return;
    const int start = int(blockIdx.y) * c.h;
    const int base = 4 * start + j;
    const BFloat16* x = io.x + base;
    const float x0 = load(x[0]), x1 = load(x[c.h]);
    const float x2 = load(x[2 * c.h]), x3 = load(x[3 * c.h]);
    const float branch = Fused ? load(io.branch_out[start + j]) : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = detail::dot(io.h_res->data + 4 * i, x0, x1, x2, x3);
        if constexpr (Fused)
            store(io.y[base + i * c.h], v + layer.alpha_post[i] * branch);
        else
            mixed[base + i * c.h] = v;
    }
}

__global__ void project_kernel(const __grid_constant__ Matrix<float> logits, int iters,
                               Matrix<float>* out) {
    if (threadIdx.x < 16) project(logits.data[threadIdx.x], iters, out);
}

__global__ void collapse_kernel(Config c, const __grid_constant__ Layer<float> layer,
                                const BFloat16* x, float* collapsed) {
    const int j = int(blockIdx.x) * threads + int(threadIdx.x);
    const int start = int(blockIdx.y) * c.h;
    if (j < c.h)
        collapsed[start + j] = collapse(x + 4 * start + j, c.h, layer.alpha_pre);
}

__global__ void rms_kernel(Config c, PreIO io, const float* collapsed) {
    const int start = int(blockIdx.x) * c.h;
    float partial = 0.f;
    for (int j = threadIdx.x; j < c.h; j += threads) {
        const float v = collapsed[start + j];
        partial += v * v;
    }
    const float scale = inverse_rms(c, partial);
    for (int j = threadIdx.x; j < c.h; j += threads)
        store(io.normalized[start + j], (collapsed[start + j] * scale) * load(io.weight[j]));
}

__global__ void expand_kernel(Config c, const __grid_constant__ Layer<float> layer,
                              PostIO io, const float* mixed) {
    const int j = int(blockIdx.x) * threads + int(threadIdx.x);
    if (j >= c.h) return;
    const int start = int(blockIdx.y) * c.h;
    const float branch = load(io.branch_out[start + j]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = 4 * start + i * c.h + j;
        store(io.y[k], mixed[k] + layer.alpha_post[i] * branch);
    }
}

dim3 tiles(Config c) {
    return dim3((c.h + threads - 1) / threads, c.m);
}

}  // namespace

cudaError_t mhc_sinkhorn_pre_rmsnorm(Config c, const Layer<float>& layer, PreIO io,
                                     cudaStream_t stream) {
    if (!detail::valid(c, io)) return cudaErrorInvalidValue;
    mhc_sinkhorn_pre_rmsnorm_kernel<<<c.m + 1, threads, c.h * sizeof(float), stream>>>(
        c, layer, io);
    return cudaGetLastError();
}

cudaError_t mhc_post_expand_residual(Config c, const Layer<float>& layer, PostIO io,
                                     cudaStream_t stream) {
    if (!detail::valid(c, io)) return cudaErrorInvalidValue;
    mhc_post_expand_residual_kernel<true><<<tiles(c), threads, 0, stream>>>(
        c, layer, io, nullptr);
    return cudaGetLastError();
}

cudaError_t split_pre(Config c, const Layer<float>& layer, PreIO io, float* collapsed,
                      cudaStream_t stream) {
    if (!detail::valid(c, io) || !collapsed) return cudaErrorInvalidValue;
    project_kernel<<<1, 32, 0, stream>>>(layer.logits, c.sinkhorn_iters, io.h_res);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    collapse_kernel<<<tiles(c), threads, 0, stream>>>(c, layer, io.x, collapsed);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    rms_kernel<<<c.m, threads, 0, stream>>>(c, io, collapsed);
    return cudaGetLastError();
}

cudaError_t split_post(Config c, const Layer<float>& layer, PostIO io, float* mixed,
                       cudaStream_t stream) {
    if (!detail::valid(c, io) || !mixed) return cudaErrorInvalidValue;
    mhc_post_expand_residual_kernel<false><<<tiles(c), threads, 0, stream>>>(
        c, layer, io, mixed);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    expand_kernel<<<tiles(c), threads, 0, stream>>>(c, layer, io, mixed);
    return cudaGetLastError();
}

cudaError_t local_memory_bytes(std::size_t* bytes) {
    if (!bytes) return cudaErrorInvalidValue;
    *bytes = 0;
    const auto query = [bytes](auto kernel) {
        cudaFuncAttributes attr{};
        const auto status = cudaFuncGetAttributes(&attr, kernel);
        if (attr.localSizeBytes > *bytes) *bytes = attr.localSizeBytes;
        return status;
    };
    for (auto status : {query(mhc_sinkhorn_pre_rmsnorm_kernel),
                        query(mhc_post_expand_residual_kernel<true>),
                        query(project_kernel), query(collapse_kernel), query(rms_kernel),
                        query(mhc_post_expand_residual_kernel<false>), query(expand_kernel)})
        if (status != cudaSuccess) return status;
    return cudaSuccess;
}

}  // namespace mhc::cuda
