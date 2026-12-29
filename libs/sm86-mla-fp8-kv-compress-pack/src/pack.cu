#include <cuda_runtime.h>

#include <mla/cuda.hpp>
#include "detail.hpp"

namespace mla {
namespace {

constexpr unsigned threads_per_row = blocks * 32;
constexpr unsigned full_warp = 0xffffffffu;

__device__ __forceinline__ float warp_scale(float peak, float limit) {
    // Nonnegative finite floats sort like their unsigned representations.
    const auto maximum = __reduce_max_sync(full_warp, __float_as_uint(peak));
    return detail::scale(__uint_as_float(maximum), limit);
}

// One CTA owns the cursor for the entire append. Each warp handles one
// latent block and the corresponding RoPE block without a scratch buffer.
__global__ void __launch_bounds__(threads_per_row * max_rows)
write_ring(const Row* __restrict__ rows, unsigned count, Slot* __restrict__ ring,
           unsigned capacity, unsigned* __restrict__ next) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned block = (threadIdx.x / 32) % blocks;
    const unsigned row = count - blockDim.x / threads_per_row + threadIdx.x / threads_per_row;
    const unsigned cursor = *next;
    const unsigned base = cursor < capacity ? cursor : cursor % capacity;
    const Row& input = rows[row];
    Slot& output = ring[detail::advance(base, row, capacity)];

    const unsigned c = block * latent_block + lane;
    const float x0 = detail::finite_or_zero(input.c_kv[c]);
    const float x1 = detail::finite_or_zero(input.c_kv[c + 32]);
    const float x2 = detail::finite_or_zero(input.c_kv[c + 64]);
    const float x3 = detail::finite_or_zero(input.c_kv[c + 96]);
    const unsigned k = block * rope_block + lane;
    const float r = lane < rope_block ? detail::finite_or_zero(input.k_pe[k]) : 0.0f;

    const float peak = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    const float cs = warp_scale(peak, 448.0f);
    const float ks = warp_scale(fabsf(r), 6.0f);
    if (lane == 0) {
        output.c_scale[block] = cs;
        output.k_scale[block] = ks;
    }
    output.c_kv[c]      = detail::fp8(x0 / cs);
    output.c_kv[c + 32] = detail::fp8(x1 / cs);
    output.c_kv[c + 64] = detail::fp8(x2 / cs);
    output.c_kv[c + 96] = detail::fp8(x3 / cs);

    const unsigned low = detail::fp4(r / ks);
    const unsigned high = __shfl_down_sync(full_warp, low, 1);
    if (lane < rope_block && (lane & 1u) == 0) {
        output.k_pe[k / 2] = static_cast<unsigned char>(low | (high << 4));
    }

    // All reads of the old cursor and all slot writes precede publication.
    __syncthreads();
    if (threadIdx.x == 0) *next = detail::advance(base, count, capacity);
}

} // namespace

cudaError_t pack_async(const Row* rows, std::uint32_t count, Slot* ring,
                       std::uint32_t capacity, std::uint32_t* next,
                       cudaStream_t stream) noexcept {
    if (!rows || !ring || !next || !capacity || !count || count > max_rows) {
        return cudaErrorInvalidValue;
    }
    // Earlier rows would be overwritten within this batch.
    const unsigned live = count < capacity ? count : capacity;
    write_ring<<<1, threads_per_row * live, 0, stream>>>(rows, count, ring, capacity, next);
    return cudaGetLastError();
}

cudaError_t writer_attributes(cudaFuncAttributes* attributes) noexcept {
    return cudaFuncGetAttributes(attributes, write_ring);
}

} // namespace mla
