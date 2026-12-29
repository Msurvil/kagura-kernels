// SPDX-License-Identifier: MIT
#include <mxfp8/cuda.hpp>
#include <mxfp8/format.hpp>
#include "validation.hpp"

#include <cuda_runtime.h>

namespace mxfp8 {
namespace {

constexpr unsigned warps = 4;

// Interleave the M independent chains while the four decoded weights are live.
template<int M>
__device__ __forceinline__ void accumulate(unsigned packed, float scale, const float4* x,
                                           int stride, float (&sum)[M]) {
    const float a = __fmul_rn(e4m3fn(static_cast<std::uint8_t>(packed)), scale);
    const float b = __fmul_rn(e4m3fn(static_cast<std::uint8_t>(packed >> 8)), scale);
    const float c = __fmul_rn(e4m3fn(static_cast<std::uint8_t>(packed >> 16)), scale);
    const float d = __fmul_rn(e4m3fn(static_cast<std::uint8_t>(packed >> 24)), scale);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float4 v = x[static_cast<std::size_t>(t) * stride];
        sum[t] = __fmaf_rn(a, v.x, sum[t]);
        sum[t] = __fmaf_rn(b, v.y, sum[t]);
        sum[t] = __fmaf_rn(c, v.z, sum[t]);
        sum[t] = __fmaf_rn(d, v.w, sum[t]);
    }
}

template<int M>
__device__ __forceinline__ void project(Group g, unsigned row, int k, float (&sum)[M]) {
    const auto offset = static_cast<std::size_t>(row) * k;
    const auto* weights = reinterpret_cast<const uint4*>(g.weights + offset);
    const auto* scales = g.scales + offset / block_size;
    const int stride = k / 4;
    // A warp reads 512 contiguous bytes. Adjacent lanes share a block scale.
    // Short final tiles still reconverge before all five shuffles.
    for (int chunk = threadIdx.x; chunk < k / 16; chunk += 32) {
        const uint4 w = weights[chunk];
        const float scale = e8m0(scales[chunk / 2]);
        const auto* x = reinterpret_cast<const float4*>(g.x) + chunk * 4;
        accumulate(w.x, scale, x,     stride, sum);
        accumulate(w.y, scale, x + 1, stride, sum);
        accumulate(w.z, scale, x + 2, stride, sum);
        accumulate(w.w, scale, x + 3, stride, sum);
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
            sum[t] = __fadd_rn(sum[t], __shfl_down_sync(0xffffffffu, sum[t], delta));
        }
    }
}

template<int M>
__global__ void fused_kernel(Problem p) {
    const unsigned row = blockIdx.x * warps + threadIdx.y;
    if (row >= static_cast<unsigned>(p.shape.n)) {
        return;
    }
    float a[M]{}, b[M]{};
    project(p.wo_a, row, p.shape.k_a, a);
    project(p.wo_b, row, p.shape.k_b, b);
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const auto i = static_cast<std::size_t>(t) * p.shape.n + row;
            p.y[i] = __fadd_rn(__fadd_rn(a[t], b[t]), p.residual[i]);
        }
    }
}

template<int M>
__global__ void group_kernel(Group g, unsigned n, int k, float* out) {
    const unsigned row = blockIdx.x * warps + threadIdx.y;
    if (row >= n) {
        return;
    }
    float sum[M]{};
    project(g, row, k, sum);
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
            out[static_cast<std::size_t>(t) * n + row] = sum[t];
        }
    }
}

__global__ void add_kernel(const float* a, const float* b, const float* residual,
                           float* y, std::size_t size) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) {
        y[i] = __fadd_rn(__fadd_rn(a[i], b[i]), residual[i]);
    }
}

template<int M>
cudaError_t launch(const Problem& p, float* scratch, cudaStream_t stream) noexcept {
    const auto s = p.shape;
    const dim3 threads(32, warps);
    const unsigned blocks = (s.n + warps - 1) / warps;
    if (!scratch) {
        fused_kernel<M><<<blocks, threads, 0, stream>>>(p);
        return cudaGetLastError();
    }
    const auto size = static_cast<std::size_t>(s.n) * M;
    float* b = scratch + size;
    group_kernel<M><<<blocks, threads, 0, stream>>>(p.wo_a, s.n, s.k_a, scratch);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    group_kernel<M><<<blocks, threads, 0, stream>>>(p.wo_b, s.n, s.k_b, b);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    add_kernel<<<static_cast<unsigned>((size + 255) / 256), 256, 0, stream>>>(
        scratch, b, p.residual, p.y, size);
    return cudaGetLastError();
}

template<class Kernel>
cudaError_t check(Kernel kernel) noexcept {
    cudaFuncAttributes attrs{};
    const auto status = cudaFuncGetAttributes(&attrs, kernel);
    if (status != cudaSuccess) {
        return status;
    }
    return attrs.localSizeBytes == 0 ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

template<int M>
cudaError_t check_all() noexcept {
    auto status = check(fused_kernel<M>);
    if (status == cudaSuccess) {
        status = check(group_kernel<M>);
    }
    if (status != cudaSuccess) {
        return status;
    }
    if constexpr (M > 1) {
        return check_all<M - 1>();
    }
    return check(add_kernel);
}

using Launcher = cudaError_t (*)(const Problem&, float*, cudaStream_t) noexcept;
constexpr Launcher launchers[] = {
    launch<1>, launch<2>, launch<3>, launch<4>, launch<5>, launch<6>, launch<7>, launch<8>
};

} // namespace

cudaError_t check_cuda_resources() noexcept {
    return check_all<8>();
}

cudaError_t fused_cuda(const Problem& p, cudaStream_t stream) noexcept {
    if (!detail::valid(p, true)) {
        return cudaErrorInvalidValue;
    }
    return launchers[p.shape.m - 1](p, nullptr, stream);
}

cudaError_t unfused_cuda(const Problem& p, float* workspace, std::size_t count,
                         cudaStream_t stream) noexcept {
    if (!detail::valid(p, true) || !detail::valid_workspace(p, workspace, count)) {
        return cudaErrorInvalidValue;
    }
    return launchers[p.shape.m - 1](p, workspace, stream);
}

} // namespace mxfp8
