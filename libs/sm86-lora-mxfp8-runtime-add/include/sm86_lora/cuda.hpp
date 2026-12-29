#pragma once

#include "sm86_lora/runtime.hpp"

#include <cuda_runtime_api.h>

namespace sm86_lora {

// Store a validated descriptor in caller-owned device memory. The pointers in
// next are device addresses. Order updates and graph replays on the same stream.
[[nodiscard]] cudaError_t set_adapter_async(Adapter* device, Adapter next,
                                            cudaStream_t stream = nullptr) noexcept;

// A null device descriptor selects a base-only launch. Otherwise provide a
// descriptor initialized above and workspace_elements(layer.m) device floats.
// The descriptor address and workspace stay fixed for the lifetime of a graph.
[[nodiscard]] cudaError_t run_async(Layer layer, const Adapter* device = nullptr,
                                    float* workspace = nullptr,
                                    cudaStream_t stream = nullptr) noexcept;

// Preflight every kernel on the current device outside stream capture.
// Returns cudaErrorLaunchOutOfResources if any kernel uses thread-local memory.
[[nodiscard]] cudaError_t check_local_memory() noexcept;

} // namespace sm86_lora
