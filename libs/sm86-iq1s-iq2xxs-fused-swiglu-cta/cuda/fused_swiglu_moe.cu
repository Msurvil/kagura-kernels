// SPDX-License-Identifier: MIT
#include "fused_swiglu_moe.cuh"
#include <cuda_fp16.h>

namespace fused_swiglu::gpu {
namespace {

constexpr unsigned threads = 256;
constexpr unsigned warps = threads / 32;

// Divergent grid indices use cached global reads instead of serialized
// constant-memory broadcasts. Each lane decodes one eight-element vector.
__device__ const std::uint64_t iq2_grid[] = {
#include "../src/iq2xxs_grid.inc"
};
__device__ const std::uint16_t iq1_grid[] = {
#include "../src/iq1s_grid.inc"
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// In shared memory transpose each 256-vector from [lane][element] to
// [element][lane]. W2 then reads one bank per lane at every step.
template<bool Shared>
__device__ __forceinline__ int position(int lane, int j) {
    return Shared ? j * 32 + lane : lane * 8 + j;
}

template<bool Shared>
__device__ __forceinline__ float accumulate(const BlockIQ2XXS& block, const float* __restrict__ x,
                                           int lane, float sum) {
    const auto& group = block.groups[lane / 4];
    const unsigned meta = group.low | (unsigned(group.high) << 16);
    const unsigned raw = (meta >> (7 * (lane % 4))) & 127u;
    const unsigned signs = raw | ((__popc(raw) & 1u) << 7);
    const auto grid = iq2_grid[group.grid[lane % 4]];
    const float d = __half2float(__ushort_as_half(block.d)) * (float(meta >> 28) + 0.5f) * 0.25f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float q = float((grid >> (8 * j)) & 255u);
        const float w = (signs & (1u << j)) ? -d * q : d * q;
        sum = __fmaf_rn(w, x[position<Shared>(lane, j)], sum);
    }
    return sum;
}

template<bool Shared>
__device__ __forceinline__ float accumulate(const BlockIQ1S& block, const float* __restrict__ x,
                                           int lane, float sum) {
    const unsigned high = block.qh[lane / 4];
    const unsigned k = block.qs[lane] | (((high >> (3 * (lane % 4))) & 7u) << 8);
    const unsigned grid = iq1_grid[k];
    const float d = __half2float(__ushort_as_half(block.d)) * float(2 * ((high >> 12) & 7u) + 1);
    const float bias = high & 0x8000u ? -1.125f : -0.875f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float q = float((grid >> (2 * j)) & 3u) + bias;
        sum = __fmaf_rn(d * q, x[position<Shared>(lane, j)], sum);
    }
    return sum;
}

template<bool Shared, class Block>
__device__ __forceinline__ float dot(const Block* __restrict__ row, const float* __restrict__ x,
                                    int blocks, int lane) {
    float sum = 0.f;
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        sum = accumulate<Shared>(row[b], x + b * block_size, lane, sum);
    }
    return warp_sum(sum);
}

template<bool Shared, class Block>
__device__ __forceinline__ void project_rows(const Block* __restrict__ w13,
                                              const float* __restrict__ x, float* __restrict__ storage,
                                              int h, int i, int first, int count) {
    const int lane = int(threadIdx.x % 32);
    const int stride = h / block_size;
    const auto* up = w13 + std::size_t(i) * stride;
    for (unsigned row = blockIdx.x * warps + threadIdx.x / 32;
         row < unsigned(count); row += gridDim.x * warps) {
        const auto offset = std::size_t(first + row) * stride;
        const float gate = dot<false>(w13 + offset, x, stride, lane);
        const float value = dot<false>(up + offset, x, stride, lane);
        if (lane == 0) {
            const int index = Shared ? int(row / 256) * 256 + position<true>((row % 256) / 8, row % 8)
                                     : int(row);
            storage[index] = (gate / (1.f + expf(-gate))) * value;
        }
    }
}

template<bool Shared, class Block>
__device__ __forceinline__ void down_rows(const Block* __restrict__ w2,
                                           const float* __restrict__ storage, float* __restrict__ y,
                                           int h, int i, int first, int count) {
    const int lane = int(threadIdx.x % 32);
    for (unsigned row = blockIdx.x * warps + threadIdx.x / 32;
         row < unsigned(h); row += gridDim.x * warps) {
        const auto offset = std::size_t(row) * (i / block_size) + first / block_size;
        const float value = dot<Shared>(w2 + offset, storage, count / block_size, lane);
        if (lane == 0) y[row] = first == 0 ? value : y[row] + value;
    }
}

template<bool Shared>
__device__ __forceinline__ void project(const ExpertView& e, const float* x, float* storage,
                                        int h, int i, int first, int count) {
    if (e.format == Format::iq2_xxs) {
        project_rows<Shared>(static_cast<const BlockIQ2XXS*>(e.w13), x, storage, h, i, first, count);
    } else {
        project_rows<Shared>(static_cast<const BlockIQ1S*>(e.w13), x, storage, h, i, first, count);
    }
}

template<bool Shared>
__device__ __forceinline__ void down(const ExpertView& e, const float* storage, float* y,
                                     int h, int i, int first, int count) {
    if (e.format == Format::iq2_xxs) {
        down_rows<Shared>(static_cast<const BlockIQ2XXS*>(e.w2), storage, y, h, i, first, count);
    } else {
        down_rows<Shared>(static_cast<const BlockIQ1S*>(e.w2), storage, y, h, i, first, count);
    }
}

// A grid-constant parameter avoids per-thread copies of the indexed route
// array. Each warp owns complete output rows. Neither pass needs atomics.
__global__ void gemv_w13_swiglu(const __grid_constant__ Plan plan,
                                const float* __restrict__ x, float* __restrict__ inter) {
    const auto s = plan.shape;
    for (unsigned t = blockIdx.y; t < unsigned(s.m); t += gridDim.y) {
        project<false>(plan.experts[t], x + std::size_t(t) * s.h, inter + std::size_t(t) * s.i,
                       s.h, s.i, 0, s.i);
    }
}

__global__ void gemv_w2(const __grid_constant__ Plan plan,
                        const float* __restrict__ inter, float* __restrict__ y) {
    const auto s = plan.shape;
    for (unsigned t = blockIdx.y; t < unsigned(s.m); t += gridDim.y) {
        down<false>(plan.experts[t], inter + std::size_t(t) * s.i, y + std::size_t(t) * s.h,
                    s.h, s.i, 0, s.i);
    }
}

__global__ void fused_swiglu_moe(const __grid_constant__ Plan plan,
                                 const float* __restrict__ x, float* __restrict__ y) {
    __shared__ float tile[tile_elements];
    const auto s = plan.shape;
    for (int start = 0; start < s.m; start += token_tile) {
        const int tokens = min(token_tile, s.m - start);
        for (int first = 0; first < s.i;) {
            const int count = min(tile_width, s.i - first);
            for (int t = 0; t < tokens; ++t) {
                project<true>(plan.experts[start + t], x + std::size_t(start + t) * s.h,
                              tile + t * tile_width, s.h, s.i, first, count);
            }
            __syncthreads();
            for (int t = 0; t < tokens; ++t) {
                down<true>(plan.experts[start + t], tile + t * tile_width,
                           y + std::size_t(start + t) * s.h, s.h, s.i, first, count);
            }
            __syncthreads(); // All W2 reads finish before shared memory reuse.
            first += count;
        }
    }
}

dim3 baseline_grid(BaselineGrid mode, int rows, int m) {
    if (mode == BaselineGrid::single_cta) return dim3(1);
    return dim3((unsigned(rows) + warps - 1) / warps, unsigned(m));
}

} // namespace

cudaError_t launch_fused(const Plan& plan, const float* x, float* y, cudaStream_t stream) noexcept {
    if (!plan.valid() || !x || !y || x == y) return cudaErrorInvalidValue;
    fused_swiglu_moe<<<1, threads, 0, stream>>>(plan, x, y);
    return cudaGetLastError();
}

cudaError_t launch_unfused(const Plan& plan, const float* x, float* inter, float* y,
                           cudaStream_t stream, BaselineGrid grid) noexcept {
    if (!plan.valid() || !x || !inter || !y || x == y || x == inter || inter == y) {
        return cudaErrorInvalidValue;
    }
    const auto s = plan.shape;
    gemv_w13_swiglu<<<baseline_grid(grid, s.i, s.m), threads, 0, stream>>>(plan, x, inter);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    gemv_w2<<<baseline_grid(grid, s.h, s.m), threads, 0, stream>>>(plan, inter, y);
    return cudaGetLastError();
}

cudaError_t resources(KernelResources& result) noexcept {
    auto status = cudaFuncGetAttributes(&result.fused, fused_swiglu_moe);
    if (status == cudaSuccess) status = cudaFuncGetAttributes(&result.w13, gemv_w13_swiglu);
    if (status == cudaSuccess) status = cudaFuncGetAttributes(&result.w2, gemv_w2);
    return status;
}

FusedSwigluGraphRunner::~FusedSwigluGraphRunner() {
    if (executable_) cudaGraphExecDestroy(executable_);
}

cudaError_t FusedSwigluGraphRunner::capture(const Plan& plan, const float* x, float* y,
                                            cudaStream_t stream) noexcept {
    if (!stream || !plan.valid() || !x || !y || x == y) return cudaErrorInvalidValue;
    auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    cudaGraph_t graph = nullptr;
    const auto submitted = launch_fused(plan, x, y, stream);
    status = cudaStreamEndCapture(stream, &graph);
    cudaGraphExec_t replacement = nullptr;
    if (submitted != cudaSuccess) status = submitted;
    if (status == cudaSuccess) status = cudaGraphInstantiateWithFlags(&replacement, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    if (status == cudaSuccess) {
        if (executable_) cudaGraphExecDestroy(executable_);
        executable_ = replacement;
    }
    return status;
}

cudaError_t FusedSwigluGraphRunner::replay(cudaStream_t stream) const noexcept {
    return executable_ ? cudaGraphLaunch(executable_, stream) : cudaErrorInvalidResourceHandle;
}

} // namespace fused_swiglu::gpu
