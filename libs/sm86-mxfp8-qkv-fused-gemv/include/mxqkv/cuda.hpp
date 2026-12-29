#pragma once

#include <mxqkv/mxqkv.hpp>
#include <cuda_runtime_api.h>

namespace mxqkv {

// Call outside capture on the current device. Checks every specialization,
// returning cudaErrorLaunchOutOfResources if any requires local memory.
[[nodiscard]] cudaError_t check_kernels() noexcept;

// Spans describe device buffers. Values and x require 16-byte alignment.
// Both calls only enqueue work on stream. Storage must outlive execution.
[[nodiscard]] cudaError_t launch_fused(const Gemv& problem,
                                       cudaStream_t stream = nullptr) noexcept;
[[nodiscard]] cudaError_t launch_separate(const Gemv& problem,
                                          cudaStream_t stream = nullptr) noexcept;

} // namespace mxqkv
