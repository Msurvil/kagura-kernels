#include "mxfp8/cuda.hpp"
#include "validate.hpp"

#include <cuda_runtime.h>
#include <array>

namespace mxfp8::gpu {
namespace {

constexpr int lanes = 32;
constexpr int threads = tile * lanes;
constexpr int strips = intermediate / tile;
constexpr int down_warps = 8;
static_assert(hidden % threads == 0 && hidden % (lanes * tile) == 0);
static_assert(strips % down_warps == 0 && sizeof(uint4) == tile);

struct Packed {
    const uint4* values;
    const unsigned char* scales;
};

struct Params {
    const float4* x;
    Packed gate, up, down;
    float* y;
};

Packed pack(Matrix w) {
    return {reinterpret_cast<const uint4*>(w.values.data()), w.exponents.data()};
}

__device__ __forceinline__ unsigned word(uint4 v, int j) {
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

__device__ __forceinline__ float component(float4 v, int j) {
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = lanes / 2; d; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

// One warp owns one intermediate channel. Consecutive lanes fetch adjacent
// 16-byte vectors, sharing an E8M0 byte between each pair of lanes.
template<int M>
__device__ __forceinline__ void gate_up(Params p, int row, int lane,
                                        float (&g)[M], float (&u)[M]) {
#pragma unroll 1
    for (int k = lane; k < hidden / tile; k += lanes) {
        const int pos = row * (hidden / tile) + k;
        const uint4 gw = p.gate.values[pos];
        const uint4 uw = p.up.values[pos];
        const float gs = e8m0(p.gate.scales[pos / 2]);
        const float us = e8m0(p.up.scales[pos / 2]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv[4], uv[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                gv[b] = gs * e4m3fn(word(gw, j) >> (8 * b));
                uv[b] = us * e4m3fn(word(uw, j) >> (8 * b));
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 x = p.x[m * (hidden / 4) + 4 * k + j];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    g[m] += gv[b] * component(x, b);
                    u[m] += uv[b] * component(x, b);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        g[m] = warp_sum(g[m]);
        u[m] = warp_sum(u[m]);
    }
}

// One lane owns a complete 16-column strip of one output row. The packed
// layout keeps loads contiguous across rows as well as within each strip.
template<int M, int Stride, class T>
__device__ __forceinline__ void down_strip(Packed w, int strip, int h,
                                           const T* a, float (&sum)[M]) {
    const uint4 d = w.values[strip * hidden + h];
    const float scale = e8m0(w.scales[(strip / 2) * hidden + h]);
#pragma unroll
    for (int i = 0; i < tile; ++i) {
        const float v = scale * e4m3fn(word(d, i / 4) >> (8 * (i % 4)));
#pragma unroll
        for (int m = 0; m < M; ++m) sum[m] += v * a[m * Stride + i];
    }
}

template<int M, bool Fuse>
__global__ __launch_bounds__(threads) void gate_kernel(Params p, float* scratch) {
    __shared__ float a[M * tile];
    const int lane = threadIdx.x % lanes;
    const int warp = threadIdx.x / lanes;
    const int row = blockIdx.x * tile + warp;
    float g[M]{}, u[M]{};
    gate_up(p, row, lane, g, u);
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float v = (g[m] / (1.0f + __expf(-g[m]))) * u[m];
            if constexpr (Fuse) a[m * tile + warp] = v;
            else scratch[m * intermediate + row] = v;
        }
    }
    if constexpr (Fuse) {
        __syncthreads();
#pragma unroll 1
        for (int h = threadIdx.x; h < hidden; h += threads) {
            float sum[M]{};
            // Keep shared reads next to their FMAs. Hoisting the entire M=8
            // tile into registers spills at 512 threads per CTA.
            down_strip<M, tile>(p.down, blockIdx.x, h, static_cast<volatile float*>(a), sum);
#pragma unroll
            for (int m = 0; m < M; ++m) atomicAdd(p.y + m * hidden + h, sum[m]);
        }
    }
}

// Unfused pass two. Each warp accumulates 1/8 of K for the same 32 rows.
// The CTA reduction writes each output once, with no output clear.
template<int M>
__global__ void down_kernel(Params p, const float* scratch) {
    constexpr int nt = down_warps * lanes;
    __shared__ float partial[M * nt];
    const int warp = threadIdx.x / lanes;
    const int h = blockIdx.x * lanes + threadIdx.x % lanes;
    float sum[M]{};
#pragma unroll 1
    for (int s = warp; s < strips; s += down_warps)
        down_strip<M, intermediate>(p.down, s, h, scratch + s * tile, sum);
#pragma unroll
    for (int m = 0; m < M; ++m) partial[m * nt + threadIdx.x] = sum[m];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float total = 0;
#pragma unroll
            for (int w = 0; w < down_warps; ++w)
                total += partial[m * nt + w * lanes + threadIdx.x];
            p.y[m * hidden + h] = total;
        }
    }
}

template<int M>
cudaError_t check() {
    cudaFuncAttributes attr{};
    for (const auto fn : {reinterpret_cast<const void*>(gate_kernel<M, true>),
                          reinterpret_cast<const void*>(gate_kernel<M, false>),
                          reinterpret_cast<const void*>(down_kernel<M>)}) {
        const auto err = cudaFuncGetAttributes(&attr, fn);
        if (err != cudaSuccess) return err;
        if (attr.localSizeBytes != 0) return cudaErrorLaunchOutOfResources;
    }
    return cudaSuccess;
}

template<int M>
cudaError_t launch(Params p, float* workspace, cudaStream_t stream) {
    if (workspace) {
        gate_kernel<M, false><<<strips, threads, 0, stream>>>(p, workspace);
        const auto err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        down_kernel<M><<<hidden / lanes, down_warps * lanes, 0, stream>>>(p, workspace);
    } else {
        const auto err = cudaMemsetAsync(p.y, 0, M * hidden * sizeof(float), stream);
        if (err != cudaSuccess) return err;
        gate_kernel<M, true><<<strips, threads, 0, stream>>>(p, nullptr);
    }
    return cudaGetLastError();
}

cudaError_t dispatch(const Problem& p, std::span<float> scratch, bool split, cudaStream_t stream) {
    if (!detail::valid(p, scratch, split, true) ||
        reinterpret_cast<std::uintptr_t>(p.input.data()) % alignof(float4) != 0)
        return cudaErrorInvalidValue;
    const Params args{reinterpret_cast<const float4*>(p.input.data()), pack(p.weights.gate),
                      pack(p.weights.up), pack(p.weights.down), p.output.data()};
    static constexpr auto launches = std::array{launch<1>, launch<2>, launch<3>, launch<4>,
                                                launch<5>, launch<6>, launch<7>, launch<8>};
    return launches[p.tokens - 1](args, scratch.data(), stream);
}

} // namespace

cudaError_t check_local_memory() noexcept {
    for (auto fn : {check<1>, check<2>, check<3>, check<4>, check<5>, check<6>, check<7>, check<8>}) {
        const auto err = fn();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

cudaError_t fused(const Problem& p, cudaStream_t stream) noexcept {
    return dispatch(p, {}, false, stream);
}

cudaError_t two_pass(const Problem& p, std::span<float> workspace, cudaStream_t stream) noexcept {
    return dispatch(p, workspace, true, stream);
}

} // namespace mxfp8::gpu
