// SPDX-License-Identifier: MIT
#pragma once

#include "doorbell/doorbell.hpp"
#include <cuda_runtime_api.h>

namespace doorbell::gpu {

// Record the event on the publishing stream after each launch, before waiting.
[[nodiscard]] WaitHooks event_hooks(cudaEvent_t event, bool block_on_expiry = false) noexcept;

// Enqueue a single sample publication. Pass the device alias of the mapped slot.
[[nodiscard]] cudaError_t launch_publish(DoorbellSlot* device_slot, std::uint64_t sequence,
                                         std::uint64_t value, cudaStream_t stream) noexcept;

} // namespace doorbell::gpu
