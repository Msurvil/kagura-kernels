// SPDX-License-Identifier: MIT
#pragma once

#include "mla.hpp"
#include <cuda_runtime_api.h>

namespace mla_fp8 {

// All tensor pointers and metadata are device addresses. Neither kernel
// allocates memory. The grid and all addresses stay fixed during capture.
cudaError_t launch(Plan plan, const Metadata* metadata, Query query, PackedKV kv,
                   const std::int32_t* indices, Partials scratch, float* latent,
                   cudaStream_t stream = nullptr) noexcept;

struct Resources {
    std::size_t stage1_local_bytes;
    std::size_t stage2_local_bytes;
    int stage1_registers;
    int stage2_registers;
};
cudaError_t kernel_resources(Resources* result) noexcept;

} // namespace mla_fp8
