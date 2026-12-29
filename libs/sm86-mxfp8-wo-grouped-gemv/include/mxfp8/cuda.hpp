// SPDX-License-Identifier: MIT
#pragma once

#include <mxfp8/gemv.hpp>
#include <cuda_runtime_api.h>

namespace mxfp8 {

// All arrays must be device-accessible. Weights and x must be 16-byte
// aligned. Launches enqueue on stream without allocation or synchronization.
[[nodiscard]] cudaError_t fused_cuda(const Problem& problem,
                                     cudaStream_t stream = nullptr) noexcept;
[[nodiscard]] cudaError_t unfused_cuda(const Problem& problem, float* workspace,
                                       std::size_t count,
                                       cudaStream_t stream = nullptr) noexcept;

// Call once outside capture. Checks every specialization on the current
// device and returns cudaErrorLaunchOutOfResources for nonzero local memory.
[[nodiscard]] cudaError_t check_cuda_resources() noexcept;

} // namespace mxfp8
