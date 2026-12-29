// SPDX-License-Identifier: MIT
#pragma once

#include "mxfp8/block.hpp"

#include <cuda_runtime_api.h>

namespace mxfp8::cuda {

// Asynchronous, allocation-free launches. All pointers refer to device memory.
// X and dense BF16 weights must be 16-byte aligned. Packed blocks can start
// at any byte. Outputs must be naturally aligned and disjoint from inputs.
cudaError_t dequantize_bf16(const BlockMXFP8* blocks, BFloat16* out,
                            int count, cudaStream_t stream = nullptr) noexcept;

// Row-major Y[M,N] = X[M,K] * W[N,K]^T. M in [1,8] or 128,
// N > 0 and K a positive multiple of 32. W is [N,K/32] blocks.
cudaError_t gemm(const BFloat16* x, const BlockMXFP8* w, float* y,
                 int m, int n, int k, cudaStream_t stream = nullptr) noexcept;

// Identical tiling with plain BF16 [N,K] weights for comparison.
cudaError_t gemm_bf16(const BFloat16* x, const BFloat16* w, float* y,
                      int m, int n, int k, cudaStream_t stream = nullptr) noexcept;

}  // namespace mxfp8::cuda
