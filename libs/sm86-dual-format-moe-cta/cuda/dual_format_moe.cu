// SPDX-License-Identifier: MIT
#include "dual_format_moe.cuh"
#include "sm86/codebooks.hpp"
#include <cuda_fp16.h>

namespace sm86 {
namespace {
// Lane-dependent lookups use read-only global storage, avoiding serialized
// constant-memory broadcasts for unrelated indices in the same warp.
__device__ detail::Table<std::uint64_t, 256> grid2 = iq2xxs_grid;
__device__ detail::Table<std::uint64_t, 2048> grid1 = iq1s_grid;
__device__ detail::Table<std::uint8_t, 128> sign_table = ksigns;

struct Vector4 {
    unsigned bytes;
    unsigned signs;
    float scale;
    float bias;
};

__device__ __forceinline__ Vector4 unpack(const BlockIQ2XXS& block, float d,
                                          unsigned v, unsigned upper) {
    const auto* q = block.qs + (v >> 2) * 8;
    const unsigned bit = (v & 3) * 7;
    const auto* p = q + 4 + (bit >> 3);
    // The metadata is only two-byte aligned. Read the two overlapping bytes.
    const unsigned index = ((p[0] | (p[1] << 8)) >> (bit & 7)) & 127;
    const unsigned mask = sign_table.data[index] >> (upper * 4);
    const auto grid = grid2.data[q[v & 3]];
    return {static_cast<unsigned>(grid >> (upper * 32)), mask,
            d * (2 * (q[7] >> 4) + 1) * 0.125f, 0.0f};
}

__device__ __forceinline__ Vector4 unpack(const BlockIQ1S& block, float d,
                                          unsigned v, unsigned upper) {
    const unsigned meta = block.qh[v >> 2];
    const unsigned index = block.qs[v] | (((meta >> (3 * (v & 3))) & 7) << 8);
    const auto grid = grid1.data[index];
    return {static_cast<unsigned>(grid >> (upper * 32)), 0,
            d * (2 * ((meta >> 12) & 7) + 1), (meta & 0x8000) ? -0.125f : 0.125f};
}

template<unsigned J>
__device__ __forceinline__ float weight(Vector4 q) {
    const int x = static_cast<signed char>(q.bytes >> (8 * J));
    return q.scale * ((q.signs & (1u << J) ? -x : x) + q.bias);
}

template<class Block>
__device__ __forceinline__ float dot_row(const Block* __restrict__ weights,
                                         const float4* __restrict__ input,
                                         unsigned blocks, unsigned lane) {
    float sum = 0;
    for (unsigned b = 0; b < blocks; ++b) {
        const Block& block = weights[b];
        const float d = __half2float(__ushort_as_half(block.d));
        // Adjacent lanes take the two halves of one grid vector. Each pass
        // reads a contiguous 128-float range. No per-thread indexed arrays.
        #pragma unroll
        for (unsigned pass = 0; pass < 2; ++pass) {
            const auto q = unpack(block, d, pass * 16 + (lane >> 1), lane & 1);
            const float4 x = input[b * 64 + pass * 32 + lane];
            sum = __fmaf_rn(weight<0>(q), x.x, sum);
            sum = __fmaf_rn(weight<1>(q), x.y, sum);
            sum = __fmaf_rn(weight<2>(q), x.z, sum);
            sum = __fmaf_rn(weight<3>(q), x.w, sum);
        }
    }
    return sum;
}

__global__ __launch_bounds__(threads_per_cta)
void dual_moe_kernel(const unsigned char* __restrict__ core,
                     const unsigned char* __restrict__ dynamic,
                     const float4* __restrict__ input,
                     const std::uint32_t* __restrict__ slots,
                     float* __restrict__ output, Problem p) {
    const unsigned route = blockIdx.z * p.top_k + blockIdx.y;
    const unsigned slot = slots[route];
    const unsigned row = blockIdx.x * rows_per_cta + (threadIdx.x >> 5);
    if (row >= p.rows) return; // whole warp, including on the last tile

    const unsigned lane = threadIdx.x & 31;
    const unsigned blocks = p.columns / QK_K;
    const auto* x = input + std::size_t{blockIdx.z} * (p.columns / 4);
    const auto row_offset = std::size_t{row} * blocks;
    const auto& e = p.experts;
    float sum;
    // Both predicates depend exclusively on the CTA's route and launch parameters.
    if (slot < e.n_core) {
        const auto* w = reinterpret_cast<const BlockIQ2XXS*>(core + slot * e.core_expert_stride);
        sum = dot_row(w + row_offset, x, blocks, lane);
    } else if (slot - e.n_core < e.n_dynamic) {
        const auto* w = reinterpret_cast<const BlockIQ1S*>(
            dynamic + (slot - e.n_core) * e.dyn_expert_stride);
        sum = dot_row(w + row_offset, x, blocks, lane);
    } else {
        // Device-side producers can change slots without a host validation pass.
        sum = __int_as_float(0x7fc00000);
    }
    #pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, shift);
    if (lane == 0) output[std::size_t{route} * p.rows + row] = sum;
}

bool aligned(const void* ptr, unsigned alignment) noexcept {
    return ptr && reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}

bool valid_buffers(const Problem& p, DeviceBuffers b) noexcept {
    return (!p.experts.n_core || aligned(b.core, 2)) &&
           (!p.experts.n_dynamic || aligned(b.dynamic, 2)) &&
           aligned(b.input, 16) && aligned(b.slots, 4) && aligned(b.output, 4);
}

cudaError_t enqueue(const Problem& p, DeviceBuffers b, const TilePlan& plan,
                    cudaStream_t stream) noexcept {
    const dim3 grid(plan.tiles_per_route, plan.ranks, plan.tokens);
    dual_moe_kernel<<<grid, threads_per_cta, 0, stream>>>(
        static_cast<const unsigned char*>(b.core), static_cast<const unsigned char*>(b.dynamic),
        reinterpret_cast<const float4*>(b.input), b.slots, b.output, p);
    return cudaGetLastError();
}
} // namespace

cudaError_t launch_dual_moe(const Problem& p, DeviceBuffers b, cudaStream_t stream) noexcept {
    const auto plan = plan_tiles(p);
    if (!plan || !valid_buffers(p, b)) return cudaErrorInvalidValue;
    return enqueue(p, b, *plan, stream);
}

DualFormatGraphRunner::~DualFormatGraphRunner() {
    if (exec_) cudaGraphExecDestroy(exec_);
}

cudaError_t DualFormatGraphRunner::capture(const Problem& p, DeviceBuffers b,
                                           cudaStream_t stream) noexcept {
    const auto plan = plan_tiles(p);
    if (exec_ || !stream || !plan || !valid_buffers(p, b)) return cudaErrorInvalidValue;

    cudaGraph_t graph = nullptr;
    auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    const auto launched = enqueue(p, b, *plan, stream);
    status = cudaStreamEndCapture(stream, &graph); // always pair with BeginCapture
    if (launched != cudaSuccess) status = launched;
    std::size_t nodes = 0;
    if (status == cudaSuccess) status = cudaGraphGetNodes(graph, nullptr, &nodes);
    if (status == cudaSuccess && nodes != 1) status = cudaErrorInvalidValue;
    cudaGraphExec_t instance = nullptr;
    if (status == cudaSuccess) status = cudaGraphInstantiateWithFlags(&instance, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    if (status == cudaSuccess) {
        exec_ = instance;
        slots_ = b.slots;
        count_ = p.tokens * p.top_k;
        slot_limit_ = std::uint64_t{p.experts.n_core} + p.experts.n_dynamic;
    }
    return status;
}

cudaError_t DualFormatGraphRunner::update_slots_async(std::span<const std::uint32_t> source,
                                                      cudaStream_t stream) const noexcept {
    if (!exec_ || source.size() != count_) return cudaErrorInvalidValue;
    for (const auto id : source) if (id >= slot_limit_) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(slots_, source.data(), source.size_bytes(), cudaMemcpyHostToDevice, stream);
}

cudaError_t DualFormatGraphRunner::replay(cudaStream_t stream) const noexcept {
    if (!exec_) return cudaErrorInvalidValue;
    return cudaGraphLaunch(exec_, stream);
}
} // namespace sm86
