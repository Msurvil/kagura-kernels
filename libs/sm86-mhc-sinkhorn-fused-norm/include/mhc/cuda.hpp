// SPDX-License-Identifier: MIT
#pragma once

#include <mhc/fused.hpp>
#include <cstddef>
#include <cuda_runtime_api.h>

namespace mhc::cuda {

// All pointers (including h_res and scratch) are device addresses.
// Config and Layer are passed by value to the kernels. No hidden work,
// allocation or synchronization. Use one stream or order with events.
cudaError_t mhc_sinkhorn_pre_rmsnorm(Config, const Layer<float>&, Pre<BFloat16>, cudaStream_t);
cudaError_t mhc_post_expand_residual(Config, const Layer<float>&, Post<BFloat16>, cudaStream_t);
cudaError_t split_pre(Config, const Layer<float>&, Pre<BFloat16>, float* collapsed, cudaStream_t);
cudaError_t split_post(Config, const Layer<float>&, Post<BFloat16>, float* mixed, cudaStream_t);

// Query outside capture. Returns the maximum local bytes per thread
// reported across all fused and split kernels on the current device.
cudaError_t local_memory_bytes(std::size_t* bytes);

}  // namespace mhc::cuda
