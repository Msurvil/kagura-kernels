#pragma once

#include "shape.hpp"

#include <cuda_runtime_api.h>
#include <cstdint>

namespace mxfp8 {

// Asynchronous launch on the supplied stream. All pointers are device pointers.
// W[N,K] and X[M,K] start on 16-byte boundaries. Y and optional residual
// are FP32 [M,N]. Only residual and Y may alias (exactly).
[[nodiscard]] cudaError_t launch(Shape shape, const std::uint8_t* e4m3,
                                 const std::uint8_t* e8m0, const float* x, float* y,
                                 const float* residual = nullptr,
                                 cudaStream_t stream = nullptr) noexcept;

// Both residual modes use the same kernel. Call outside stream capture.
[[nodiscard]] cudaError_t query_kernel_local_bytes(int m, std::size_t& bytes) noexcept;

} // namespace mxfp8
