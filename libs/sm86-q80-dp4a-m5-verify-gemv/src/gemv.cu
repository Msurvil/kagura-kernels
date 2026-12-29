#include "q80/cuda.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace q80 {
namespace {

constexpr int warps_per_cta = 4;
constexpr int warp_width = 32;
using Byte = unsigned char;

// Both policies use the read-only path. Only the streaming weight loads
// demote lines in L1 and request evict-first placement in L2.
__device__ __forceinline__ unsigned long long evict_first() {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

template<bool Streaming>
__device__ __forceinline__ unsigned short read16(const Byte* p) {
    unsigned short value;
    if constexpr (Streaming) {
        asm("ld.global.nc.L1::evict_first.L2::cache_hint.u16 %0, [%1], %2;"
            : "=h"(value) : "l"(p), "l"(evict_first()));
    } else {
        asm("ld.global.nc.u16 %0, [%1];" : "=h"(value) : "l"(p));
    }
    return value;
}

template<bool Streaming>
__device__ __forceinline__ int read32(const Byte* p) {
    int value;
    if constexpr (Streaming) {
        asm("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
            : "=r"(value) : "l"(p), "l"(evict_first()));
    } else {
        asm("ld.global.nc.u32 %0, [%1];" : "=r"(value) : "l"(p));
    }
    return value;
}

template<bool Streaming>
__device__ __forceinline__ int2 read64(const Byte* p) {
    int2 value;
    if constexpr (Streaming) {
        asm("ld.global.nc.L1::evict_first.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(value.x), "=r"(value.y) : "l"(p), "l"(evict_first()));
    } else {
        asm("ld.global.nc.v2.u32 {%0,%1}, [%2];"
            : "=r"(value.x), "=r"(value.y) : "l"(p));
    }
    return value;
}

struct Slice {
    int2 bytes;
    float scale;
};

// Each group of four lanes loads a 32-byte window in one vector instruction.
// In a 136-byte tile the aligned windows begin at 0,32,72,104. Replace
// any scale bits in those windows by the omitted quants. The same permutation
// is applied to X and W, so the signed dot product is unchanged.
template<int J, bool Streaming>
__device__ __forceinline__ Slice load(const Block* block, int lane, unsigned mask) {
    const auto* p = reinterpret_cast<const Byte*>(block);
    int2 v;
    unsigned short d;
    if constexpr (J == 0) {
        v = read64<Streaming>(p + lane * 8);
        d = static_cast<unsigned short>(__shfl_sync(mask, v.x, 0, 4));
        const int tail = read16<Streaming>(p + 32);
        if (lane == 0) v.x = __byte_perm(v.x, tail, 0x5432);
    } else if constexpr (J == 1) {
        v = read64<Streaming>(p + 32 + lane * 8);
        d = static_cast<unsigned short>(__shfl_sync(mask, v.x, 0, 4) >> 16);
        const int tail = read32<Streaming>(p + 64);
        if (lane == 0) v.x = tail;
    } else if constexpr (J == 2) {
        v = read64<Streaming>(p + 72 + lane * 8);
        const int head = read32<Streaming>(p + 68);
        d = static_cast<unsigned short>(head);
        if (lane == 3) v.y = __byte_perm(head, v.y, 0x5432);
    } else if constexpr (J == 3) {
        v = read64<Streaming>(p + 104 + lane * 8);
        d = read16<Streaming>(p + 102);
    } else {
        // Unaligned rows and tails: no look-ahead, no padding required.
        const auto* q = p + 2 + lane * 8;
        v.x = __byte_perm(read16<Streaming>(q), read16<Streaming>(q + 2), 0x5410);
        v.y = __byte_perm(read16<Streaming>(q + 4), read16<Streaming>(q + 6), 0x5410);
        d = read16<Streaming>(p);
    }
    return {v, __half2float(__ushort_as_half(d))};
}

__device__ __forceinline__ float product(Slice w, Slice x, unsigned mask) {
    int dot = __dp4a(w.bytes.x, x.bytes.x, 0);
    dot = __dp4a(w.bytes.y, x.bytes.y, dot);
    dot += __shfl_xor_sync(mask, dot, 1, 4);
    dot += __shfl_xor_sync(mask, dot, 2, 4);
    return __fmul_rn(__int2float_rn(dot), __fmul_rn(w.scale, x.scale));
}

__device__ __forceinline__ void store_sum(float sum, float* dst, int lane) {
    // The four lanes of each group have identical sums. Combine eight groups.
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, 16));
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, 8));
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, 4));
    if (lane == 0) *dst = sum;
}

template<int M>
struct Tile {
    float accum[M];

    template<int J>
    __device__ __forceinline__ void add(Slice w, const Block* x, std::size_t stride,
                                         int lane, unsigned mask) {
#pragma unroll
        for (int i = 0; i < M; ++i) {
            const Slice a = load<J, false>(x + i * stride, lane, mask);
            accum[i] = __fadd_rn(accum[i], product(w, a, mask));
        }
    }

    __device__ __forceinline__ void store(float* dst, std::size_t stride, int lane) {
#pragma unroll
        for (int i = 0; i < M; ++i) {
            store_sum(accum[i], dst + i * stride, lane);
        }
    }
};

// Speculative verify: issue five independent activation reads for a single
// weight slice. Keep all five token accumulators live until the final tree.
template<>
struct Tile<5> {
    float a, b, c, d, e;

    template<int J>
    __device__ __forceinline__ void add(Slice w, const Block* x, std::size_t stride,
                                         int lane, unsigned mask) {
        const Slice x0 = load<J, false>(x, lane, mask);
        const Slice x1 = load<J, false>(x + stride, lane, mask);
        const Slice x2 = load<J, false>(x + 2 * stride, lane, mask);
        const Slice x3 = load<J, false>(x + 3 * stride, lane, mask);
        const Slice x4 = load<J, false>(x + 4 * stride, lane, mask);
        a = __fadd_rn(a, product(w, x0, mask));
        b = __fadd_rn(b, product(w, x1, mask));
        c = __fadd_rn(c, product(w, x2, mask));
        d = __fadd_rn(d, product(w, x3, mask));
        e = __fadd_rn(e, product(w, x4, mask));
    }

    __device__ __forceinline__ void store(float* dst, std::size_t stride, int lane) {
        store_sum(a, dst, lane);
        store_sum(b, dst + stride, lane);
        store_sum(c, dst + 2 * stride, lane);
        store_sum(d, dst + 3 * stride, lane);
        store_sum(e, dst + 4 * stride, lane);
    }
};

template<int M, bool Streaming>
__global__ void gemv(const Block* weights, const Block* inputs,
                     float* __restrict__ output, int n, int blocks) {
    const unsigned row = blockIdx.x * warps_per_cta + threadIdx.x / warp_width;
    if (row >= static_cast<unsigned>(n)) return;

    const int lane = threadIdx.x % warp_width;
    const int sub = lane % 4;
    const unsigned mask = 0xfu << (lane - sub);
    const Block* w = weights + static_cast<std::size_t>(row) * blocks;
    Tile<M> tile{};
    const auto address = reinterpret_cast<std::uintptr_t>(w) |
                         reinterpret_cast<std::uintptr_t>(inputs);
    if (blocks % 4 == 0 && (address & 7) == 0) {
        for (int i = lane - sub; i < blocks; i += 32) {
            tile.template add<0>(load<0, Streaming>(w + i, sub, mask), inputs + i,
                                 blocks, sub, mask);
            tile.template add<1>(load<1, Streaming>(w + i, sub, mask), inputs + i,
                                 blocks, sub, mask);
            tile.template add<2>(load<2, Streaming>(w + i, sub, mask), inputs + i,
                                 blocks, sub, mask);
            tile.template add<3>(load<3, Streaming>(w + i, sub, mask), inputs + i,
                                 blocks, sub, mask);
        }
    } else {
        for (int i = lane - sub; i < blocks; i += 32) {
#pragma unroll 1
            for (int j = i; j < i + 4 && j < blocks; ++j) {
                tile.template add<-1>(load<-1, Streaming>(w + j, sub, mask), inputs + j,
                                      blocks, sub, mask);
            }
        }
    }
    tile.store(output + row, n, lane);
}

template<class Action>
cudaError_t dispatch(int m, LoadPolicy policy, Action action) {
    if (policy != LoadPolicy::streaming && policy != LoadPolicy::cached) {
        return cudaErrorInvalidValue;
    }
    const bool stream = policy == LoadPolicy::streaming;
    switch (m) {
    case 1: return action(stream ? gemv<1, true> : gemv<1, false>);
    case 2: return action(stream ? gemv<2, true> : gemv<2, false>);
    case 3: return action(stream ? gemv<3, true> : gemv<3, false>);
    case 4: return action(stream ? gemv<4, true> : gemv<4, false>);
    case 5: return action(stream ? gemv<5, true> : gemv<5, false>);
    case 6: return action(stream ? gemv<6, true> : gemv<6, false>);
    case 7: return action(stream ? gemv<7, true> : gemv<7, false>);
    case 8: return action(stream ? gemv<8, true> : gemv<8, false>);
    default: return cudaErrorInvalidValue;
    }
}

} // namespace

cudaError_t launch(Shape shape, const Block* weights, const Block* inputs,
                   float* output, LoadPolicy policy, cudaStream_t stream) noexcept {
    if (!shape.valid() || !weights || !inputs || !output) {
        return cudaErrorInvalidValue;
    }
    return dispatch(shape.m, policy, [&](auto kernel) {
        const unsigned grid = (static_cast<unsigned>(shape.n) + warps_per_cta - 1) / warps_per_cta;
        kernel<<<grid, warps_per_cta * warp_width, 0, stream>>>(
            weights, inputs, output, shape.n, shape.k / block_size);
        return cudaGetLastError();
    });
}

cudaError_t attributes(int m, LoadPolicy policy, cudaFuncAttributes* result) noexcept {
    if (!result) return cudaErrorInvalidValue;
    return dispatch(m, policy, [&](auto kernel) {
        return cudaFuncGetAttributes(result, kernel);
    });
}

} // namespace q80
