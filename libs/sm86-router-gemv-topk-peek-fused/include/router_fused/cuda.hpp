// SPDX-License-Identifier: MIT
#pragma once

#include "router_fused/router.hpp"
#include <cuda_runtime_api.h>

namespace router_fused {

// Zero once before first use, outside capture. Dedicate this device object
// and its mapped mailbox to a single ordered stream of nonoverlapping launches.
struct DeviceState {
    unsigned int arrivals;
    std::uint32_t sequence;
};

// Request arrays reside on device. mapped points to the device alias returned
// by cudaHostGetDevicePointer. Only the request descriptor is copied by value.
[[nodiscard]] cudaError_t launch(const Request& request, Mailbox* mapped,
                                 DeviceState* state, cudaStream_t stream = nullptr) noexcept;

[[nodiscard]] cudaError_t kernel_attributes(cudaFuncAttributes& attributes) noexcept;

}  // namespace router_fused
