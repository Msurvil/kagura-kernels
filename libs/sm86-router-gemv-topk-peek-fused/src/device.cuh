// SPDX-License-Identifier: MIT
#pragma once

#include <cuda_runtime.h>
#include "router_fused/cuda.hpp"
#include "scoring.hpp"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#error "The mapped mailbox requires PTX scoped memory operations (sm_70 or newer)"
#endif

namespace router_fused::device {

inline constexpr unsigned mask = 0xffffffffu;
inline constexpr int warp = 32;
inline constexpr int warps = max_experts / warp;
inline constexpr int threads = 1024;

__device__ __forceinline__ void write_route(Route* slot, unsigned id, float weight) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::
                 "l"(&slot->expert_id), "r"(id) : "memory");
    asm volatile("st.relaxed.sys.global.f32 [%0], %1;" ::
                 "l"(&slot->weight), "f"(weight) : "memory");
#endif
}

// Called only by warp 0 of each token/router block. Sync the payload writers
// before lane 0 joins the system-scope RMW chain. The last arrival acquires
// all earlier writes, resets the count via atom.inc and rings exactly once.
__device__ __forceinline__ void complete(Mailbox* mapped, DeviceState* state, int blocks) {
    __syncwarp(mask);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (threadIdx.x == 0) {
        const unsigned last = static_cast<unsigned>(blocks - 1);
        unsigned old;
        asm volatile("atom.acq_rel.sys.global.inc.u32 %0, [%1], %2;"
                     : "=r"(old) : "l"(&state->arrivals), "r"(last) : "memory");
        if (old == last) {
            const auto next = detail::next_sequence(state->sequence);
            state->sequence = next;  // device-private state, never mapped
            asm volatile("st.release.sys.global.u32 [%0], %1;" ::
                         "l"(&mapped->sequence), "r"(next) : "memory");
        }
    }
#endif
}

__device__ __forceinline__ float dot(const float* x, const float* row, int lane) {
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
#pragma unroll 2
    for (int i = lane; i < hidden; i += 128) {
        a += x[i] * row[i];
        b += x[i + 32] * row[i + 32];
        c += x[i + 64] * row[i + 64];
        d += x[i + 96] * row[i + 96];
    }
    float sum = (a + c) + (b + d);
#pragma unroll
    for (int delta = 16; delta != 0; delta /= 2) {
        sum += __shfl_down_sync(mask, sum, delta);
    }
    return sum;
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int delta = 16; delta != 0; delta /= 2) {
        value = fmaxf(value, __shfl_xor_sync(mask, value, delta));
    }
    return value;
}

// Both stages map increasing lanes to increasing disjoint ID ranges.
__device__ __forceinline__ int winner(float rank) {
    const float best = warp_max(rank);
    return __ffs(__ballot_sync(mask, rank == best)) - 1;
}

struct Shortlists {
    // Odd stride keeps the initial list heads in distinct shared-memory banks.
    int ids[warps][max_peek_k + 1];
    float ranks[warps][max_peek_k + 1];
};

// All threads participate. Each warp sorts just the first K of its 32 experts.
// Warp 0 then merges the sorted lists, keeping one selected ID per lane.
__device__ __forceinline__ void select(const float* logits, Shortlists& lists, const Router& router,
                                       int experts, int k, Route* output, Mailbox* mailbox,
                                       DeviceState* state, int blocks) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % warp;
    const int group = tid / warp;
    const float inactive = -__int_as_float(0x7f800000);
    if (tid < experts) {
        float rank = detail::rank_score(router, logits[tid], tid);
        for (int index = 0; index < k; ++index) {
            if (lane == winner(rank)) {
                lists.ids[group][index] = tid;
                lists.ranks[group][index] = rank;
                rank = inactive;
            }
        }
    }
    __syncthreads();
    if (group != 0) {
        return;
    }

    int head = 0;
    int selected = 0;
    for (int index = 0; index < k; ++index) {
        const float rank = lane < experts / warp ? lists.ranks[lane][head] : inactive;
        const int source = winner(rank);
        const int id = lane < experts / warp ? lists.ids[lane][head] : 0;
        const int chosen = __shfl_sync(mask, id, source);
        if (lane == index) {
            selected = chosen;
        }
        head += lane == source;
    }

    const float z = logits[selected];
    const float shift = warp_max(lane < k ? detail::exponent(router.mode, z) : inactive);
    const float value = lane < k ? detail::mass(router.mode, z, shift) : 0.0f;
    float sum = value;
#pragma unroll
    for (int delta = 4; delta != 0; delta /= 2) {
        sum += __shfl_down_sync(mask, sum, delta);
    }
    sum = __shfl_sync(mask, sum, 0);
    if (lane < k) {
        write_route(output + lane, static_cast<unsigned>(selected),
                    (value / sum) * router.routed_scaling_factor);
    }
    complete(mailbox, state, blocks);
}

}  // namespace router_fused::device
