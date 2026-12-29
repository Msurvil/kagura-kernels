// SPDX-License-Identifier: MIT
#pragma once

#include <wkv/projection.hpp>
#include <cuda_runtime_api.h>

namespace wkv::gpu {

// Check all kernel specializations before capture. Nonzero local memory is an
// error even in Release builds. A compatible device must be current.
[[nodiscard]] cudaError_t verify_no_local_memory() noexcept;

// All spans refer to device memory. Initialize one device unsigned to zero
// before first use. It is reset by the kernel and must be exclusive per flight.
[[nodiscard]] cudaError_t fused(const Request& request, std::span<unsigned> counter,
                                cudaStream_t stream = nullptr) noexcept;

// Three launches. Provide weight_count floats of disjoint device storage.
[[nodiscard]] cudaError_t separate(const Request& request, std::span<float> expanded,
                                   cudaStream_t stream = nullptr) noexcept;

}  // namespace wkv::gpu
