// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "sparse_indexer/indexer.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace sparse_indexer {

// Device storage is allocated once by the constructor. exact() and two_stage()
// only enqueue fixed-shape kernels, so either method can be called while a CUDA
// graph stream is being captured.
class CudaWorkspace final {
 public:
  explicit CudaWorkspace(std::size_t max_context,
                         std::size_t candidate_blocks =
                             kDefaultCandidateBlocks);
  ~CudaWorkspace();

  CudaWorkspace(const CudaWorkspace&) = delete;
  CudaWorkspace& operator=(const CudaWorkspace&) = delete;
  CudaWorkspace(CudaWorkspace&&) = delete;
  CudaWorkspace& operator=(CudaWorkspace&&) = delete;

  cudaError_t exact(const float* device_scores, std::size_t length,
                    std::int32_t* device_output,
                    cudaStream_t stream = nullptr) noexcept;
  cudaError_t two_stage(const float* device_scores, std::size_t length,
                        std::int32_t* device_output,
                        const TwoStageOptions& options = {},
                        cudaStream_t stream = nullptr) noexcept;

  std::size_t max_context() const noexcept { return max_context_; }
  std::size_t candidate_capacity() const noexcept { return candidate_capacity_; }

 private:
  std::size_t max_context_ = 0;
  std::size_t max_blocks_ = 0;
  std::size_t candidate_capacity_ = 0;
  std::size_t score_sort_size_ = 0;
  std::size_t block_sort_size_ = 0;
  std::size_t token_sort_size_ = 0;
  float* score_values_ = nullptr;
  std::int32_t* score_indices_ = nullptr;
  float* block_values_ = nullptr;
  std::int32_t* block_indices_ = nullptr;
  float* token_values_ = nullptr;
  std::int32_t* token_indices_ = nullptr;
};

}  // namespace sparse_indexer
