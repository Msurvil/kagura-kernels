// SPDX-License-Identifier: MIT
#include "dual_lora/cuda.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace dual_lora {
namespace {

constexpr unsigned threads = 512;
constexpr unsigned warps = threads / 32;
static_assert(hidden % 128 == 0);

template<DType type>
using Element = std::conditional_t<type == DType::fp32, float, std::uint16_t>;

template<DType type>
__device__ __forceinline__ float decode(Element<type> v) {
    if constexpr (type == DType::fp16) return __half2float(__ushort_as_half(v));
    if constexpr (type == DType::bf16) return __uint_as_float(static_cast<unsigned>(v) << 16);
    return v;
}

template<DType type>
__device__ __forceinline__ float4 load4(const Element<type>* p) {
    if constexpr (type == DType::fp32) {
        return *reinterpret_cast<const float4*>(p);
    } else {
        const uint2 packed = *reinterpret_cast<const uint2*>(p);
        return make_float4(decode<type>(static_cast<std::uint16_t>(packed.x)),
                           decode<type>(static_cast<std::uint16_t>(packed.x >> 16)),
                           decode<type>(static_cast<std::uint16_t>(packed.y)),
                           decode<type>(static_cast<std::uint16_t>(packed.y >> 16)));
    }
}

// One warp owns Rank/16 independent dots. Each lane shares its x values
// across the same columns of several transposed A rows.
template<unsigned Rank, DType A, bool vectorized>
__device__ __forceinline__ void shrink(const float* x, const Element<A>* a, float* tmp) {
    constexpr unsigned groups = Rank / warps;
    constexpr unsigned width = vectorized ? 4 : 1;
    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    float sums[groups] = {};

    #pragma unroll 4
    for (unsigned h = 0; h < hidden; h += 32 * width) {
        const unsigned start = h + lane * width;
        if constexpr (vectorized) {
            const float4 v = load4<DType::fp32>(x + start);
            #pragma unroll
            for (unsigned g = 0; g < groups; ++g) {
                const auto w = load4<A>(a + (warp + g * warps) * hidden + start);
                sums[g] = fmaf(v.x, w.x, sums[g]);
                sums[g] = fmaf(v.y, w.y, sums[g]);
                sums[g] = fmaf(v.z, w.z, sums[g]);
                sums[g] = fmaf(v.w, w.w, sums[g]);
            }
        } else {
            // Natural scalar alignment is sufficient for sliced adapter pools.
            #pragma unroll
            for (unsigned g = 0; g < groups; ++g) {
                const float w = decode<A>(a[(warp + g * warps) * hidden + start]);
                sums[g] = fmaf(x[start], w, sums[g]);
            }
        }
    }
    #pragma unroll
    for (unsigned g = 0; g < groups; ++g) {
        float dot = sums[g];
        #pragma unroll
        for (unsigned delta = 16; delta; delta >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        }
        if (lane == 0) tmp[warp + g * warps] = dot;
    }
}

__device__ __forceinline__ void report(unsigned* faults, unsigned fault) {
    if (faults && threadIdx.x == 0 && blockIdx.x == 0) atomicOr(faults, fault);
}

template<unsigned Rank, DType A, DType B>
__global__ void __launch_bounds__(threads) fuse(Problem p, unsigned* faults, unsigned tile_width) {
    const unsigned row = blockIdx.y;
    const unsigned id = p.route_slots.data[row];
    if (id >= p.table.slots.size) {
        report(faults, invalid_route);
        return;
    }
    // All early returns are CTA-uniform and precede the barrier. Inactive
    // slots need neither a resident adapter nor a valid offset or scale.
    const unsigned word = p.table.active_words.data[id / 32];
    if (!(word & (1u << (id % 32)))) return;
    const Slot slot = p.table.slots.data[id];
    if (slot.a_offset > p.a.size || Rank * hidden > p.a.size - slot.a_offset ||
        slot.b_offset > p.b.size || Rank * intermediate > p.b.size - slot.b_offset) {
        report(faults, invalid_offset);
        return;
    }
    if (!isfinite(slot.alpha_over_r)) {
        report(faults, invalid_scale);
        return;
    }

    const float* x = p.x.data + (row / routes_per_token) * hidden;
    const auto* a = static_cast<const Element<A>*>(p.a.data) + slot.a_offset;
    const auto* b = static_cast<const Element<B>*>(p.b.data) + slot.b_offset;
    __shared__ float tmp[Rank];
    if (reinterpret_cast<std::uintptr_t>(a) % (4 * sizeof(Element<A>)) == 0 &&
        reinterpret_cast<std::uintptr_t>(x) % alignof(float4) == 0) {
        shrink<Rank, A, true>(x, a, tmp);
    } else {
        shrink<Rank, A, false>(x, a, tmp);
    }
    __syncthreads();

    // Tiles have disjoint ownership, including repeated routes to one slot.
    float* out = p.out_f32.data + row * intermediate;
    for (unsigned i = threadIdx.x; i < tile_width; i += threads) {
        const unsigned col = blockIdx.x * tile_width + i;
        float delta = 0;
        #pragma unroll 16
        for (unsigned k = 0; k < Rank; ++k) {
            delta = fmaf(tmp[k], decode<B>(b[k * intermediate + col]), delta);
        }
        out[col] = fmaf(slot.alpha_over_r, delta, out[col]);
    }
}

template<unsigned Rank, DType A, DType B>
cudaError_t enqueue(const Problem& p, cudaStream_t stream, unsigned* faults) {
    // With few routed rows, redundant shrinks expose more parallelism without
    // a global intermediate. At high M a single CTA owns the entire row.
    const unsigned tiles = p.tokens == 1 ? 6 : p.tokens <= 2 ? 3 : p.tokens <= 4 ? 2 : 1;
    const dim3 grid(tiles, p.tokens * routes_per_token);
    fuse<Rank, A, B><<<grid, threads, 0, stream>>>(p, faults, intermediate / tiles);
    return cudaGetLastError();
}

template<unsigned Rank, DType A>
cudaError_t select_b(const Problem& p, cudaStream_t stream, unsigned* faults) {
    switch (p.b.type) {
    case DType::fp16: return enqueue<Rank, A, DType::fp16>(p, stream, faults);
    case DType::bf16: return enqueue<Rank, A, DType::bf16>(p, stream, faults);
    case DType::fp32: return enqueue<Rank, A, DType::fp32>(p, stream, faults);
    }
    return cudaErrorInvalidValue;
}

template<unsigned Rank>
cudaError_t select_a(const Problem& p, cudaStream_t stream, unsigned* faults) {
    switch (p.a.type) {
    case DType::fp16: return select_b<Rank, DType::fp16>(p, stream, faults);
    case DType::bf16: return select_b<Rank, DType::bf16>(p, stream, faults);
    case DType::fp32: return select_b<Rank, DType::fp32>(p, stream, faults);
    }
    return cudaErrorInvalidValue;
}

}  // namespace

cudaError_t launch(const Problem& p, cudaStream_t stream, unsigned* faults) noexcept {
    if (validate_layout(p) != Status::ok ||
        reinterpret_cast<std::uintptr_t>(faults) % alignof(unsigned) != 0) {
        return cudaErrorInvalidValue;
    }
    switch (p.rank) {
    case 16: return select_a<16>(p, stream, faults);
    case 32: return select_a<32>(p, stream, faults);
    case 64: return select_a<64>(p, stream, faults);
    }
    return cudaErrorInvalidValue;
}

}  // namespace dual_lora
