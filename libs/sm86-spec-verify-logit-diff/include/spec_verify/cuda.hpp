// SPDX-License-Identifier: MIT
#pragma once

#include <spec_verify/verify.hpp>
#include <cuda_runtime_api.h>

namespace spec_verify {

// Enqueue one kernel on stream. No synchronization, allocation or attribute queries.
// Invalid metadata returns cudaErrorInvalidValue without launching a kernel.
[[nodiscard]] cudaError_t launch(const Batch& batch, cudaStream_t stream = nullptr) noexcept;

// Call outside capture on each device. Reports cudaErrorLaunchOutOfResources if
// any compiled variant requires per-thread local memory.
[[nodiscard]] cudaError_t check_kernels() noexcept;

} // namespace spec_verify
