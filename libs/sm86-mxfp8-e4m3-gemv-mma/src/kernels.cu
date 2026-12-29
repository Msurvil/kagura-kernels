// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>

#include "mxfp8/cuda.hpp"
#include "registers.hpp"

namespace mxfp8::cuda {
namespace {

constexpr int warps = 4;
constexpr int threads = 32 * warps;
using Address = std::uintptr_t;

__device__ __forceinline__ unsigned load_word(Address address) {
    unsigned v;
    asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ unsigned four_bytes(const unsigned char* p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8) |
           (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
}

// Fetch 8 bytes from a 33-byte stride. Aligned loads may overlap neighbors,
// but never cross either end of the caller's allocation.
__device__ __forceinline__ uint4 fragment(const BlockMXFP8* w, std::size_t index,
                                          unsigned lane4, std::size_t count) {
    const auto* p = w[index].values + 8 * lane4;
    const Address base = reinterpret_cast<Address>(w);
    const Address address = reinterpret_cast<Address>(p);
    const Address aligned = address & ~Address(3);
    unsigned lo, hi;
    if (aligned >= base && aligned + 12 <= base + count * sizeof(BlockMXFP8)) {
        const unsigned a = load_word(aligned);
        const unsigned b = load_word(aligned + 4);
        const unsigned c = load_word(aligned + 8);
        const unsigned shift = (address & 3u) * 8u;
        lo = __funnelshift_r(a, b, shift);
        hi = __funnelshift_r(b, c, shift);
    } else {
        lo = four_bytes(p);
        hi = four_bytes(p + 4);
    }
    return detail::convert8<uint4>(lo, hi, w[index].scale);
}

__device__ __forceinline__ uint4 fragment(const BFloat16* w, std::size_t index,
                                          unsigned lane4, std::size_t) {
    return reinterpret_cast<const uint4*>(w)[index * 4 + lane4];
}

struct alignas(16) Sum {
    float a, b, c, d;
};

// A is weights [16,16], B is activations transposed [16,8]. Each group
// of four lanes uses the same permutation of K in both operands. Registers
// x,y hold the first K tile and z,w the second, covering one MX block.
__device__ __forceinline__ void mma16(Sum& sum, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(sum.a), "+f"(sum.b), "+f"(sum.c), "+f"(sum.d)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma32(Sum& sum, uint4 a, uint4 b, uint4 x) {
    mma16(sum, a.x, b.x, a.y, b.y, x.x, x.y);
    mma16(sum, a.z, b.z, a.w, b.w, x.z, x.w);
}

template<class W>
__device__ __forceinline__ uint4 weights(const W* w, unsigned row, unsigned n,
                                         unsigned blocks, unsigned block, unsigned t) {
    if (row >= n) return {};
    return fragment(w, std::size_t(row) * blocks + block, t, std::size_t(n) * blocks);
}

__device__ __forceinline__ void store(Sum sum, float* y, unsigned m, unsigned n,
                                      unsigned row, unsigned col) {
    const std::size_t offset = std::size_t(row) * n + col;
    if (row < m && col < n) y[offset] = sum.a;
    if (row + 1 < m && col < n) y[offset + n] = sum.b;
    if (row < m && col + 8 < n) y[offset + 8] = sum.c;
    if (row + 1 < m && col + 8 < n) y[offset + n + 8] = sum.d;
}

__global__ void unpack_kernel(const BlockMXFP8* w, BFloat16* out, unsigned count) {
    const unsigned idx = blockIdx.x * (threads / 4) + threadIdx.x / 4;
    if (idx >= count) return;
    const unsigned t = threadIdx.x % 4;
    const uint4 v = fragment(w, idx, t, count);
    BFloat16* p = out + std::size_t(idx) * block_size + t * 8;
    if (!(reinterpret_cast<Address>(p) & 15u)) {
        *reinterpret_cast<uint4*>(p) = v;
    } else {
        p[0] = BFloat16(v.x); p[1] = BFloat16(v.x >> 16);
        p[2] = BFloat16(v.y); p[3] = BFloat16(v.y >> 16);
        p[4] = BFloat16(v.z); p[5] = BFloat16(v.z >> 16);
        p[6] = BFloat16(v.w); p[7] = BFloat16(v.w >> 16);
    }
}

// Decode: split K across four warps, keeping a single CTA responsible for
// the entire output tile. No atomics or inter-CTA reduction workspace.
template<class W>
__global__ void decode_kernel(const BFloat16* x, const W* w, float* y,
                              unsigned m, unsigned n, unsigned blocks) {
    __shared__ Sum partial[warps][32];
    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const unsigned g = lane / 4, t = lane % 4;
    const unsigned col = blockIdx.x * 16 + g;
    Sum sum{};
    for (unsigned i = warp; i < blocks; i += warps) {
        const auto a = weights(w, col, n, blocks, i, t);
        const auto b = weights(w, col + 8, n, blocks, i, t);
        const auto act = g < m ? fragment(x, std::size_t(g) * blocks + i, t, 0) : uint4{};
        mma32(sum, a, b, act);
    }
    if (warp != 0) partial[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int j = 1; j < warps; ++j) {
            const Sum v = partial[j][lane];
            sum.a += v.a; sum.b += v.b; sum.c += v.c; sum.d += v.d;
        }
        store(sum, y, m, n, 2 * t, col);
    }
}

// Prefill / shared expert: one 64x64 CTA. Four warps share an activation
// tile. Each warp reuses its decoded 16x32 weight fragment eight times.
template<class W>
__global__ void dense_kernel(const BFloat16* x, const W* w, float* y,
                             unsigned n, unsigned blocks) {
    __shared__ uint4 tile[64 * 4];
    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const unsigned g = lane / 4, t = lane % 4;
    const unsigned col = blockIdx.x * 64 + warp * 16 + g;
    const unsigned row = blockIdx.y * 64;
    Sum sums[8]{};
    for (unsigned i = 0; i < blocks; ++i) {
        #pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned idx = j * threads + threadIdx.x;
            tile[idx] = fragment(x, std::size_t(row + idx / 4) * blocks + i, t, 0);
        }
        const auto a = weights(w, col, n, blocks, i, t);
        const auto b = weights(w, col + 8, n, blocks, i, t);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            mma32(sums[j], a, b, tile[j * 32 + lane]);
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        store(sums[j], y, 128, n, row + j * 8 + 2 * t, col);
}

template<class W>
cudaError_t launch(const BFloat16* x, const W* w, float* y,
                   int m, int n, int k, cudaStream_t stream) noexcept {
    if (!x || !w || !y || n < 1 || k < 1 || k % block_size ||
        (m != 128 && (m < 1 || m > 8)) ||
        (reinterpret_cast<Address>(x) % 16) || (reinterpret_cast<Address>(y) % alignof(float)) ||
        (sizeof(W) == sizeof(BFloat16) && reinterpret_cast<Address>(w) % 16))
        return cudaErrorInvalidValue;
    const unsigned blocks = k / block_size;
    if (m == 128)
        dense_kernel<<<dim3((n + 63u) / 64, 2), threads, 0, stream>>>(x, w, y, n, blocks);
    else
        decode_kernel<<<(n + 15u) / 16, threads, 0, stream>>>(x, w, y, m, n, blocks);
    return cudaGetLastError();
}

}  // namespace

cudaError_t dequantize_bf16(const BlockMXFP8* blocks, BFloat16* out,
                            int count, cudaStream_t stream) noexcept {
    if (!blocks || !out || count < 1 || reinterpret_cast<Address>(out) % alignof(BFloat16))
        return cudaErrorInvalidValue;
    constexpr unsigned per_cta = threads / 4;
    unpack_kernel<<<(count + per_cta - 1) / per_cta, threads, 0, stream>>>(blocks, out, count);
    return cudaGetLastError();
}

cudaError_t gemm(const BFloat16* x, const BlockMXFP8* w, float* y,
                 int m, int n, int k, cudaStream_t stream) noexcept {
    return launch(x, w, y, m, n, k, stream);
}

cudaError_t gemm_bf16(const BFloat16* x, const BFloat16* w, float* y,
                      int m, int n, int k, cudaStream_t stream) noexcept {
    return launch(x, w, y, m, n, k, stream);
}

}  // namespace mxfp8::cuda
