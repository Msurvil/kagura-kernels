#pragma once

#include "mxfp8/swiglu.hpp"
#include <cuda_runtime_api.h>

namespace mxfp8::gpu {

// Check all compiled kernels on the current device before capture or timing.
// Returns cudaErrorLaunchOutOfResources if any kernel uses local memory.
cudaError_t check_local_memory() noexcept;

// All spans refer to device memory. Input and weight values must be 16-byte aligned.
// Enqueue on stream with no synchronization or allocation. Fused clears output.
cudaError_t fused(const Problem& problem, cudaStream_t stream) noexcept;
cudaError_t two_pass(const Problem& problem, std::span<float> workspace,
                     cudaStream_t stream) noexcept;

} // namespace mxfp8::gpu
