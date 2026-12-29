// SPDX-License-Identifier: MIT
#pragma once

#include "dual_lora/dual_lora.hpp"
#include <cuda_runtime_api.h>

namespace dual_lora {

// Invalid device routes are skipped. If provided, faults is a device word
// that the caller clears before launch. The kernel atomically ORs these bits.
enum DeviceFault : unsigned { invalid_route = 1, invalid_offset = 2, invalid_scale = 4 };

// All buffers in problem must be device accessible. The call is asynchronous,
// does not allocate, and can be captured on the supplied stream.
[[nodiscard]] cudaError_t launch(const Problem& problem, cudaStream_t stream,
                                 unsigned* faults = nullptr) noexcept;

}  // namespace dual_lora
