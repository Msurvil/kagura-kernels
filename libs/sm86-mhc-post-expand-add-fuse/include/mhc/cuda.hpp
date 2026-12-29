#pragma once

#include <mhc/post_expand.hpp>
#include <cuda_runtime_api.h>

namespace mhc {

// Call once per device before capture. Checks all four kernels, returning
// cudaErrorLaunchOutOfResources if any requires thread-local memory.
[[nodiscard]] cudaError_t check_local_memory() noexcept;

// Asynchronous and capture-safe. All nonempty spans must refer to device-accessible
// memory and remain valid until completion, including any graph replays.
[[nodiscard]] cudaError_t launch_fused(const Operation& op, cudaStream_t stream) noexcept;
[[nodiscard]] cudaError_t launch_split(const Operation& op, Scratch scratch,
                                       cudaStream_t stream) noexcept;

} // namespace mhc
