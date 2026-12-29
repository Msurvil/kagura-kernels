// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include "doorbell/cuda.hpp"
#include "doorbell/publish.cuh"

namespace doorbell::gpu {
namespace {

__global__ void publish_kernel(DoorbellSlot* slot, std::uint64_t sequence, std::uint64_t value) {
    publish(slot, sequence, value);
}

ProbeResult query(void* context) noexcept {
    const auto result = cudaEventQuery(static_cast<cudaEvent_t>(context));
    if (result == cudaSuccess) return ProbeResult::Complete;
    if (result == cudaErrorNotReady) return ProbeResult::Pending;
    return ProbeResult::Error;
}

ProbeResult synchronize(void* context) noexcept {
    return cudaEventSynchronize(static_cast<cudaEvent_t>(context)) == cudaSuccess
        ? ProbeResult::Complete : ProbeResult::Error;
}

} // namespace

WaitHooks event_hooks(cudaEvent_t event, bool block_on_expiry) noexcept {
    return {event, query, block_on_expiry ? synchronize : nullptr};
}

cudaError_t launch_publish(DoorbellSlot* device_slot, std::uint64_t sequence,
                           std::uint64_t value, cudaStream_t stream) noexcept {
    publish_kernel<<<1, 1, 0, stream>>>(device_slot, sequence, value);
    return cudaGetLastError();
}

} // namespace doorbell::gpu
