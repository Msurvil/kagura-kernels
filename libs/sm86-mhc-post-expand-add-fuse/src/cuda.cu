#include <mhc/cuda.hpp>

#include "validate.hpp"

#include <cuda_bf16.h>

namespace mhc {
namespace {

constexpr int threads = 64;
static_assert(hidden % threads == 0);

__device__ __forceinline__ float widen(bf16 value) {
    return __bfloat162float(__ushort_as_bfloat16(value.bits));
}

__device__ __forceinline__ bf16 narrow(float value) {
    return {__bfloat16_as_ushort(__float2bfloat16_rn(value))};
}

// One lane owns a hidden column across all streams. Loading the whole column
// first allows output == residual without inter-thread communication.
template<bool Fuse>
__global__ void writeback(const bf16* residual, const float* __restrict__ mix, bf16* output,
                          const bf16* routed, const bf16* shared, const float* __restrict__ post,
                          const bf16* __restrict__ expanded) {
    const int t = blockIdx.y;
    const int h = blockIdx.x * threads + threadIdx.x;
    const int base = t * streams * hidden + h;
    float sum = 0.0f;
    if constexpr (Fuse) {
        const int k = t * hidden + h;
        sum = widen(narrow(__fadd_rn(widen(routed[k]), widen(shared[k]))));
    }
    float x[streams];
#pragma unroll
    for (int i = 0; i < streams; ++i) {
        x[i] = widen(residual[base + i * hidden]);
    }
#pragma unroll
    for (int s = 0; s < streams; ++s) {
        const int row = t * streams + s;
        const int k = base + s * hidden;
        float delta;
        if constexpr (Fuse) {
            delta = widen(narrow(__fmul_rn(sum, post[row])));
        } else {
            delta = widen(expanded[k]);
        }
        float value = x[s];
        if (mix) {
            value = 0.0f;
#pragma unroll
            for (int i = 0; i < streams; ++i) {
                value = __fmaf_rn(mix[row * streams + i], x[i], value);
            }
        }
        output[k] = narrow(__fadd_rn(value, delta));
    }
}

__global__ void add_experts(const bf16* routed, const bf16* shared, bf16* sum) {
    const int k = blockIdx.x * threads + threadIdx.x;
    sum[k] = narrow(__fadd_rn(widen(routed[k]), widen(shared[k])));
}

__global__ void post_expand(const bf16* sum, const float* __restrict__ post, bf16* expanded) {
    const int t = blockIdx.y;
    const int h = blockIdx.x * threads + threadIdx.x;
    const float value = widen(sum[t * hidden + h]);
#pragma unroll
    for (int s = 0; s < streams; ++s) {
        const int row = t * streams + s;
        expanded[row * hidden + h] = narrow(__fmul_rn(value, post[row]));
    }
}

template<class Kernel>
cudaError_t check_kernel(Kernel kernel) noexcept {
    cudaFuncAttributes attributes{};
    const auto status = cudaFuncGetAttributes(&attributes, kernel);
    if (status != cudaSuccess) {
        return status;
    }
    return attributes.localSizeBytes == 0 ? cudaSuccess : cudaErrorLaunchOutOfResources;
}

} // namespace

cudaError_t check_local_memory() noexcept {
    auto status = check_kernel(writeback<true>);
    if (status == cudaSuccess) status = check_kernel(add_experts);
    if (status == cudaSuccess) status = check_kernel(post_expand);
    if (status == cudaSuccess) status = check_kernel(writeback<false>);
    return status;
}

cudaError_t launch_fused(const Operation& op, cudaStream_t stream) noexcept {
    if (!detail::valid(op)) {
        return cudaErrorInvalidValue;
    }

    const dim3 grid(hidden / threads, op.m);
    writeback<true><<<grid, threads, 0, stream>>>(
        op.residual.data(), op.mix.empty() ? nullptr : op.mix.data(), op.output.data(),
        op.routed.data(), op.shared.data(), op.post.data(), nullptr);
    return cudaGetLastError();
}

cudaError_t launch_split(const Operation& op, Scratch scratch, cudaStream_t stream) noexcept {
    if (!detail::valid(op, &scratch)) {
        return cudaErrorInvalidValue;
    }

    const dim3 grid(hidden / threads, op.m);
    add_experts<<<op.m * hidden / threads, threads, 0, stream>>>(
        op.routed.data(), op.shared.data(), scratch.sum.data());
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    post_expand<<<grid, threads, 0, stream>>>(scratch.sum.data(), op.post.data(),
                                               scratch.expanded.data());
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    writeback<false><<<grid, threads, 0, stream>>>(
        op.residual.data(), op.mix.empty() ? nullptr : op.mix.data(), op.output.data(),
        nullptr, nullptr, nullptr, scratch.expanded.data());
    return cudaGetLastError();
}

} // namespace mhc
