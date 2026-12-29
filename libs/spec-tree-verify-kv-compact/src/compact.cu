#include "spec_tree_kv/cuda.hpp"

#include <cuda_runtime.h>

namespace spec_tree_kv {
namespace {

struct Schedule {
    Move moves[max_depth];
    unsigned count;
};

// Each thread owns the same byte range in every slot for the entire schedule.
// Even swaps never require communication between threads or blocks.
template<class Lane>
__global__ void compact_kv_slots_kernel(Lane* pool, std::size_t width,
                                        const Schedule schedule) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t lane = blockIdx.x * blockDim.x + threadIdx.x;
         lane < width; lane += stride) {
#pragma unroll
        for (unsigned i = 0; i < max_depth; ++i) {
            if (i < schedule.count) {
                const Move move = schedule.moves[i];
                Lane* src = pool + move.source * width + lane;
                Lane* dst = pool + move.destination * width + lane;
                const Lane value = *src;
                if (move.swap) {
                    *src = *dst;
                }
                *dst = value;
            }
        }
    }
}

template<class Lane>
cudaError_t launch(void* pool, std::size_t slot_bytes, Schedule schedule,
                   cudaStream_t stream) noexcept {
    constexpr unsigned threads = 128;
    const std::size_t width = slot_bytes / sizeof(Lane);
    const std::size_t blocks = (width - 1) / threads + 1;
    const auto grid = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
    compact_kv_slots_kernel<Lane><<<grid, threads, 0, stream>>>(
        static_cast<Lane*>(pool), width, schedule);
    return cudaGetLastError();
}

} // namespace

cudaError_t compact_kv_slots_async(void* device_pool, std::size_t pool_bytes,
                                   std::size_t slot_bytes, const CompactionPlan& plan,
                                   cudaStream_t stream) noexcept {
    if (!plan.fits(pool_bytes, slot_bytes) ||
        (plan.required_slots() != 0 && device_pool == nullptr)) {
        return cudaErrorInvalidValue;
    }
    if (plan.move_count() == 0) {
        return cudaSuccess;
    }
    Schedule schedule{};
    schedule.count = static_cast<unsigned>(plan.move_count());
    for (unsigned i = 0; i < schedule.count; ++i) {
        schedule.moves[i] = plan.move(i);
    }
    // Scalar lanes keep the saved source of a swap in registers.
    if (slot_bytes % sizeof(std::uint64_t) == 0 &&
        reinterpret_cast<std::uintptr_t>(device_pool) % alignof(std::uint64_t) == 0) {
        return launch<std::uint64_t>(device_pool, slot_bytes, schedule, stream);
    }
    return launch<unsigned char>(device_pool, slot_bytes, schedule, stream);
}

cudaError_t compact_kv_local_bytes(std::size_t& bytes) noexcept {
    cudaFuncAttributes aligned{}, scalar{};
    auto status = cudaFuncGetAttributes(&aligned, compact_kv_slots_kernel<std::uint64_t>);
    if (status != cudaSuccess) {
        return status;
    }
    status = cudaFuncGetAttributes(&scalar, compact_kv_slots_kernel<unsigned char>);
    if (status == cudaSuccess) {
        bytes = aligned.localSizeBytes > scalar.localSizeBytes
                    ? aligned.localSizeBytes : scalar.localSizeBytes;
    }
    return status;
}

} // namespace spec_tree_kv
