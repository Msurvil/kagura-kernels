#include <cuda_runtime.h>
#include <mxqkv/cuda.hpp>

#include "dequant.hpp"

namespace mxqkv {
namespace {

constexpr int lanes = 32;
constexpr int warps = 4;
constexpr int bytes_per_lane = sizeof(uint4);
constexpr int tile = lanes * bytes_per_lane;
static_assert(k % tile == 0 && block_size == 2 * bytes_per_lane);
static_assert(nq % warps == 0 && nkv % warps == 0);

template<int M>
__device__ __forceinline__ void accumulate(unsigned packed, float scale,
                                           const float4* x, float (&sums)[M]) {
    const float a = detail::element(packed) * scale;
    const float b = detail::element(packed >> 8) * scale;
    const float c = detail::element(packed >> 16) * scale;
    const float d = detail::element(packed >> 24) * scale;
#pragma unroll
    for (int token = 0; token < M; ++token) {
        const float4 v = __ldg(x + token * (k / 4));
        sums[token] = __fmaf_rn(a, v.x, sums[token]);
        sums[token] = __fmaf_rn(b, v.y, sums[token]);
        sums[token] = __fmaf_rn(c, v.z, sums[token]);
        sums[token] = __fmaf_rn(d, v.w, sums[token]);
    }
}

// One warp owns a projection row. Each of its ten tiles reads 512
// consecutive value bytes and 16 scale bytes, sharing a scale per lane pair.
template<int M>
__global__ void gemv(const uint4* __restrict__ values,
                     const unsigned char* __restrict__ scales,
                     const float4* __restrict__ x, float* __restrict__ q,
                     float* __restrict__ key, float* __restrict__ v, int start) {
    const int lane = threadIdx.x % lanes;
    const int row = start + blockIdx.x * warps + threadIdx.x / lanes;
    float sums[M] = {};
#pragma unroll 1
    for (int base = 0; base < k; base += tile) {
        const int j = base + lane * bytes_per_lane;
        const uint4 w = __ldg(values + (row * k + j) / bytes_per_lane);
        const float s = detail::scale(__ldg(scales + row * blocks_per_row + j / block_size));
        const float4* input = x + j / 4;
        accumulate(w.x, s, input, sums);
        accumulate(w.y, s, input + 1, sums);
        accumulate(w.z, s, input + 2, sums);
        accumulate(w.w, s, input + 3, sums);
    }
#pragma unroll
    for (int token = 0; token < M; ++token) {
#pragma unroll
        for (int offset = lanes / 2; offset > 0; offset /= 2) {
            sums[token] += __shfl_down_sync(0xffffffffu, sums[token], offset);
        }
    }
    if (lane == 0) {
        const int stride = row < nq ? nq : nkv;
        const int col = row < nq ? row : (row - nq) % nkv;
        float* out = row < nq ? q : (row < nq + nkv ? key : v);
#pragma unroll
        for (int token = 0; token < M; ++token) {
            out[token * stride + col] = sums[token];
        }
    }
}

template<int M>
cudaError_t enqueue(const Gemv& p, cudaStream_t stream, int start, int width) {
    gemv<M><<<width / warps, warps * lanes, 0, stream>>>(
        reinterpret_cast<const uint4*>(p.values.data()), p.scales.data(),
        reinterpret_cast<const float4*>(p.x.data()), p.q.data(), p.key.data(),
        p.v.data(), start);
    return cudaGetLastError();
}

template<class Operation>
cudaError_t dispatch(int m, Operation op) {
    switch (m) {
    case 1: return op.template operator()<1>();
    case 2: return op.template operator()<2>();
    case 3: return op.template operator()<3>();
    case 4: return op.template operator()<4>();
    case 5: return op.template operator()<5>();
    case 6: return op.template operator()<6>();
    case 7: return op.template operator()<7>();
    case 8: return op.template operator()<8>();
    default: return cudaErrorInvalidValue;
    }
}

cudaError_t launch(const Gemv& p, cudaStream_t stream, bool separate) {
    if (!p.valid() || reinterpret_cast<std::uintptr_t>(p.values.data()) % alignof(uint4) ||
        reinterpret_cast<std::uintptr_t>(p.x.data()) % alignof(float4)) {
        return cudaErrorInvalidValue;
    }
    return dispatch(p.m, [&]<int M>() {
        if (!separate) {
            return enqueue<M>(p, stream, 0, rows);
        }
        auto error = enqueue<M>(p, stream, 0, nq);
        if (error != cudaSuccess) {
            return error;
        }
        error = enqueue<M>(p, stream, nq, nkv);
        if (error != cudaSuccess) {
            return error;
        }
        return enqueue<M>(p, stream, nq + nkv, nkv);
    });
}

} // namespace

cudaError_t check_kernels() noexcept {
    cudaFuncAttributes attrs{};
    for (int m = 1; m <= max_m; ++m) {
        const auto error = dispatch(m, [&attrs]<int M>() {
            auto status = cudaFuncGetAttributes(&attrs, gemv<M>);
            if (status == cudaSuccess && attrs.localSizeBytes != 0) {
                return cudaErrorLaunchOutOfResources;
            }
            return status;
        });
        if (error != cudaSuccess) {
            return error;
        }
    }
    return cudaSuccess;
}

cudaError_t launch_fused(const Gemv& p, cudaStream_t stream) noexcept {
    return launch(p, stream, false);
}

cudaError_t launch_separate(const Gemv& p, cudaStream_t stream) noexcept {
    return launch(p, stream, true);
}

} // namespace mxqkv
