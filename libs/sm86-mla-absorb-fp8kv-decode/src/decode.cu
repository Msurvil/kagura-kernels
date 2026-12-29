// SPDX-License-Identifier: MIT
#include "mla_fp8/cuda.hpp"
#include <cuda_runtime.h>

namespace mla_fp8 {
namespace {
constexpr unsigned full_warp = 0xffffffffu;
constexpr int lanes = 32;
constexpr int warps = 4;
constexpr int threads = lanes * warps;
constexpr int channels = d_c / lanes;
static_assert(d_c % threads == 0 && d_rope == 2 * lanes);

__device__ __forceinline__ float negative_infinity() {
    return __uint_as_float(0xff800000u);
}

// Integer reconstruction of normals, including exponent 15. Handle the
// seven subnormals, both signed zeros and the two NaNs without a lookup.
__device__ __forceinline__ float from_fp8(unsigned x) {
    const unsigned mag = x & 127u;
    unsigned bits = (mag << 20) + (120u << 23);
    if (mag < 8) bits = __float_as_uint(static_cast<float>(mag) * 0x1p-9f);
    if (mag == 127) bits = 0x7fc00000u;
    return __uint_as_float(bits | ((x & 128u) << 24));
}

template<bool Maximum>
__device__ __forceinline__ float warp_reduce(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        const float y = __shfl_down_sync(full_warp, x, offset);
        x = Maximum ? fmaxf(x, y) : x + y;
    }
    return __shfl_sync(full_warp, x, 0);
}

// One warp owns one (query, head, split). Four heads in a CTA visit the
// same KV rows. A lane owns columns lane + 32*i for the full online pass.
__global__ void stage1(Plan p, const Metadata* metadata, Query q, PackedKV kv,
                       const std::int32_t* indices, Partials work, int scale_shift) {
    const int head = static_cast<int>(blockIdx.x) * warps + threadIdx.x / lanes;
    if (head >= p.heads) return;
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.y;
    const int h = row * p.heads + head;
    const int split = blockIdx.z;
    const int part = h * p.splits + split;
    const Metadata m = *metadata;
    const bool sparse = m.top_k != 0;
    const bool ok = m.seq_len > 0 && m.seq_len <= max_seq_len && m.top_k >= 0 &&
                    m.top_k <= max_top_k && (!sparse || indices);
    const int count = ok ? (sparse ? m.top_k : m.seq_len) : 0;
    const int first = count * split / p.splits;
    const int last = count * (split + 1) / p.splits;
    const int rope_shift = scale_shift < 6 ? scale_shift : 6;

    float query[channels];
    float acc[channels];
#pragma unroll
    for (int i = 0; i < channels; ++i) {
        query[i] = q.absorbed[h * d_c + i * lanes + lane];
        acc[i] = 0;
    }
    const float rope0 = q.rope[h * d_rope + lane];
    const float rope1 = q.rope[h * d_rope + lanes + lane];
    float maximum = negative_infinity();
    float sum = 0;
    for (int j = first; j < last; ++j) {
        const int t = sparse ? indices[row * m.top_k + j] : j;
        if (static_cast<unsigned>(t) >= static_cast<unsigned>(m.seq_len)) continue;
        const auto* pe = kv.k_pe + t * d_rope + lane;
        const auto* ps = kv.k_scales + ((t * d_rope) >> rope_shift);
        const float k0 = from_fp8(pe[0]) * ps[0];
        const float k1 = from_fp8(pe[lanes]) * ps[lanes >> rope_shift];
        float dot = rope0 * k0 + rope1 * k1;
        const auto* c = kv.c_kv + t * d_c + lane;
        const auto* cs = kv.c_scales + ((t * d_c) >> scale_shift);
        float value[channels];
#pragma unroll
        for (int i = 0; i < channels; ++i) {
            value[i] = from_fp8(c[i * lanes]) * cs[(i * lanes) >> scale_shift];
            dot += query[i] * value[i];
        }
        const float logit = warp_reduce<false>(dot) * p.softmax_scale;
        const bool raised = logit > maximum;
        const float factor = expf(raised ? maximum - logit : logit - maximum);
        const float alpha = raised ? factor : 1.0f;
        const float beta = raised ? 1.0f : factor;
        maximum = fmaxf(maximum, logit);
        sum = sum * alpha + beta;
#pragma unroll
        for (int i = 0; i < channels; ++i)
            acc[i] = acc[i] * alpha + value[i] * beta;
    }
#pragma unroll
    for (int i = 0; i < channels; ++i)
        work.out_partial[part * d_c + i * lanes + lane] = acc[i];
    if (!lane) {
        work.max_l[part] = maximum;
        work.sum_exp[part] = sum;
    }
}

template<bool Maximum>
__device__ __forceinline__ float block_reduce(float x, float* leaders) {
    const int lane = threadIdx.x % lanes;
    const float reduced = warp_reduce<Maximum>(x);
    if (!lane) leaders[threadIdx.x / lanes] = reduced;
    __syncthreads();
    const float identity = Maximum ? negative_infinity() : 0.0f;
    return warp_reduce<Maximum>(lane < warps ? leaders[lane] : identity);
}

// Each CTA merges all splits for 128 adjacent output columns. The two
// block reductions also publish every split's weight to every warp.
__global__ void stage2(Plan p, Partials work, float* latent) {
    __shared__ float weights[max_splits];
    __shared__ float leaders[2][warps];
    const int h = blockIdx.z * p.heads + blockIdx.y;
    const int base = h * p.splits;
    const int tid = threadIdx.x;
    const int col = blockIdx.x * threads + tid;
    float maximum = negative_infinity();
    for (int s = tid; s < p.splits; s += threads)
        maximum = fmaxf(maximum, work.max_l[base + s]);
    maximum = block_reduce<true>(maximum, leaders[0]);

    float sum = 0;
    for (int s = tid; s < p.splits; s += threads) {
        const float mass = work.sum_exp[base + s];
        const float factor = mass > 0 ? expf(work.max_l[base + s] - maximum) : 0.0f;
        weights[s] = factor;
        sum += factor * mass;
    }
    sum = block_reduce<false>(sum, leaders[1]);
    float out = 0;
    for (int s = 0; s < p.splits; ++s)
        out += weights[s] * work.out_partial[(base + s) * d_c + col];
    latent[h * d_c + col] = sum > 0 ? out / sum : 0.0f;
}
} // namespace

cudaError_t launch(Plan p, const Metadata* metadata, Query q, PackedKV kv,
                   const std::int32_t* indices, Partials work, float* latent,
                   cudaStream_t stream) noexcept {
    if (!valid(p) || !metadata || !q.absorbed || !q.rope || !kv.c_kv || !kv.k_pe ||
        !kv.c_scales || !kv.k_scales || !work.out_partial || !work.max_l ||
        !work.sum_exp || !latent) return cudaErrorInvalidValue;
    int shift = 0;
    for (int size = p.block_size; size > 1; size >>= 1) ++shift;
    const dim3 first((p.heads + warps - 1) / warps, p.rows, p.splits);
    stage1<<<first, threads, 0, stream>>>(p, metadata, q, kv, indices, work, shift);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    const dim3 second(d_c / threads, p.heads, p.rows);
    stage2<<<second, threads, 0, stream>>>(p, work, latent);
    return cudaGetLastError();
}

cudaError_t kernel_resources(Resources* result) noexcept {
    if (!result) return cudaErrorInvalidValue;
    cudaFuncAttributes a{}, b{};
    auto status = cudaFuncGetAttributes(&a, stage1);
    if (status != cudaSuccess) return status;
    status = cudaFuncGetAttributes(&b, stage2);
    if (status == cudaSuccess)
        *result = {a.localSizeBytes, b.localSizeBytes, a.numRegs, b.numRegs};
    return status;
}
} // namespace mla_fp8
