#include <mxfp8/cuda.hpp>
#include <cuda_runtime.h>
#include "decode_bits.hpp"

namespace mxfp8 {
namespace {

constexpr int rows_per_cta = 8;
constexpr int threads = rows_per_cta * 32;
constexpr int tile_blocks = 32;
constexpr unsigned full_warp = 0xffffffffu;

__device__ __forceinline__ float unpack(unsigned byte, float scale) {
    // Preserve binary32 subnormals until after the bias correction.
    return __fmul_rn(__uint_as_float(detail::embedded_bits(byte)), 0x1p120f) * scale;
}

// Each lane reads one vector from each contiguous 512-byte half of the
// warp's tile. Exchange the spare vector with the adjacent lane so one
// thread owns a complete block, without strided global loads.
__device__ __forceinline__ void pair_words(unsigned& lo, unsigned& hi, bool odd) {
    const unsigned peer = __shfl_xor_sync(full_warp, odd ? lo : hi, 1);
    lo = odd ? peer : lo;
    hi = odd ? hi : peer;
}

// A ninth float4 pads the shared row. Eight lanes can fetch a float4 each
// from different blocks in one conflict-free 128-byte transaction.
using InputTile = float4[32][9];

template<int M>
__device__ __forceinline__ void dot4(unsigned word, float scale, const InputTile* tile,
                                     int lane, int group, float (&acc)[M]) {
    const float w0 = unpack(word, scale);
    const float w1 = unpack(word >> 8, scale);
    const float w2 = unpack(word >> 16, scale);
    const float w3 = unpack(word >> 24, scale);
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const float4 v = tile[t][lane][group];
        acc[t] = __fmaf_rn(w0, v.x, acc[t]);
        acc[t] = __fmaf_rn(w1, v.y, acc[t]);
        acc[t] = __fmaf_rn(w2, v.z, acc[t]);
        acc[t] = __fmaf_rn(w3, v.w, acc[t]);
    }
}

template<int M>
__global__ void decode(const uint4* __restrict__ weights, const std::uint8_t* __restrict__ scales,
                       const float4* __restrict__ x, float* y, const float* residual,
                       int n, int blocks) {
    __shared__ InputTile tile[M];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int row = blockIdx.x * rows_per_cta + tid / 32;
    const bool odd = (lane & 1) != 0;
    const int block = lane / 2 + (odd ? 16 : 0);
    const auto row_base = static_cast<std::size_t>(row) * blocks;
    const auto x_stride = static_cast<std::size_t>(blocks) * 8;
    float acc[M]{};

#pragma unroll 1
    for (int base = 0; base < blocks; base += tile_blocks) {
        const int remaining = blocks - base;
        const int input_block = tid / 8;
        // Inverse of the lane -> block permutation used by pair_words.
        const int slot = 2 * (input_block % 16) + input_block / 16;
        if (base != 0) __syncthreads();
#pragma unroll
        for (int t = 0; t < M; ++t) {
            tile[t][slot][tid % 8] = input_block < remaining
                ? x[t * x_stride + base * 8 + tid] : make_float4(0, 0, 0, 0);
        }

        uint4 a{}, b{};
        float scale = 0.0f;
        if (row < n) {
            const auto offset = (row_base + base) * 2 + lane;
            if (lane < remaining * 2) a = weights[offset];
            if (lane + 32 < remaining * 2) b = weights[offset + 32];
            if (block < remaining) {
                const auto e = scales[row_base + base + block];
                scale = __uint_as_float(detail::scale_bits(e));
            }
        }
        pair_words(a.x, b.x, odd);
        pair_words(a.y, b.y, odd);
        pair_words(a.z, b.z, odd);
        pair_words(a.w, b.w, odd);
        __syncthreads();
        dot4(a.x, scale, tile, lane, 0, acc);
        dot4(a.y, scale, tile, lane, 1, acc);
        dot4(a.z, scale, tile, lane, 2, acc);
        dot4(a.w, scale, tile, lane, 3, acc);
        dot4(b.x, scale, tile, lane, 4, acc);
        dot4(b.y, scale, tile, lane, 5, acc);
        dot4(b.z, scale, tile, lane, 6, acc);
        dot4(b.w, scale, tile, lane, 7, acc);
    }

#pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
            acc[t] += __shfl_down_sync(full_warp, acc[t], delta);
        }
    }
    if (lane == 0 && row < n) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
            const auto i = static_cast<std::size_t>(t) * n + row;
            y[i] = residual ? acc[t] + residual[i] : acc[t];
        }
    }
}

template<class F>
cudaError_t dispatch(int m, F action) {
    switch (m) {
        case 1: return action.template operator()<1>();
        case 2: return action.template operator()<2>();
        case 4: return action.template operator()<4>();
        case 5: return action.template operator()<5>();
        case 8: return action.template operator()<8>();
        default: return cudaErrorInvalidValue;
    }
}

} // namespace

cudaError_t launch(Shape s, const std::uint8_t* e4m3, const std::uint8_t* e8m0,
                   const float* x, float* y, const float* residual, cudaStream_t stream) noexcept {
    if (!s.valid() || !e4m3 || !e8m0 || !x || !y ||
        (reinterpret_cast<std::uintptr_t>(e4m3) | reinterpret_cast<std::uintptr_t>(x)) % 16 ||
        (reinterpret_cast<std::uintptr_t>(y) | reinterpret_cast<std::uintptr_t>(residual)) % 4) {
        return cudaErrorInvalidValue;
    }
    const int grid = (s.n - 1) / rows_per_cta + 1;
    return dispatch(s.m, [&]<int M>() {
        decode<M><<<grid, threads, 0, stream>>>(reinterpret_cast<const uint4*>(e4m3), e8m0,
            reinterpret_cast<const float4*>(x), y, residual, s.n, s.k / block_size);
        return cudaGetLastError();
    });
}

cudaError_t query_kernel_local_bytes(int m, std::size_t& bytes) noexcept {
    return dispatch(m, [&]<int M>() {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, decode<M>);
        if (status == cudaSuccess) bytes = attributes.localSizeBytes;
        return status;
    });
}

} // namespace mxfp8
