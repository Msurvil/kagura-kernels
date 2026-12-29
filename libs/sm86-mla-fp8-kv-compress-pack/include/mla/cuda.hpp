#pragma once

#include <mla/pack.hpp>
#include <cuda_runtime_api.h>

namespace mla {

// All pointers address disjoint device storage. Order accesses to a given
// ring and its cursor on the same stream or with explicit dependencies.
[[nodiscard]] cudaError_t pack_async(const Row* rows, std::uint32_t count,
                                     Slot* ring, std::uint32_t capacity,
                                     std::uint32_t* next, cudaStream_t stream) noexcept;

// Inspect the actual fused kernel outside graph capture.
[[nodiscard]] cudaError_t writer_attributes(cudaFuncAttributes* attributes) noexcept;

} // namespace mla
