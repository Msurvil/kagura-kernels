#pragma once

#include <dual_moe/gemv.hpp>
#include <cuda_runtime_api.h>

namespace dual_moe {

// Enqueue exactly one kernel on stream. The caller owns all pointed-to storage
// until completion. Invalid metadata returns cudaErrorInvalidValue.
[[nodiscard]] cudaError_t gemv_cuda(const Batch& batch, cudaStream_t stream) noexcept;

// Call outside capture, once per device. Returns cudaErrorLaunchOutOfResources
// if the loaded kernel has nonzero local memory usage.
[[nodiscard]] cudaError_t check_kernel(cudaFuncAttributes& attributes) noexcept;

} // namespace dual_moe
