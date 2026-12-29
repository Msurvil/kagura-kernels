// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT

#include "sparse_indexer/cuda_indexer.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace sparse_indexer {
namespace {

constexpr int kThreads = 256;

std::size_t checked_block_count(std::size_t max_context) {
  if (max_context == 0 || max_context > kMaximumContextLength) {
    throw std::invalid_argument("invalid CUDA sparse indexer context length");
  }
  return (max_context + kBlockSize - 1) / kBlockSize;
}

std::size_t checked_candidate_count(std::size_t candidate_blocks) {
  if (candidate_blocks == 0 ||
      candidate_blocks > kMaximumContextLength / kBlockSize) {
    throw std::invalid_argument("invalid CUDA sparse indexer candidate count");
  }
  return candidate_blocks;
}

__device__ bool better_device(float lhs, int lhs_index, float rhs,
                              int rhs_index) {
  const bool lhs_nan = isnan(lhs);
  const bool rhs_nan = isnan(rhs);
  if (lhs_nan != rhs_nan) return !lhs_nan;
  if (!lhs_nan && lhs != rhs) return lhs > rhs;
  return lhs_index < rhs_index;
}

__device__ bool swap_for_direction(float lhs, int lhs_index, float rhs,
                                   int rhs_index, bool ascending) {
  return ascending ? better_device(rhs, rhs_index, lhs, lhs_index)
                   : better_device(lhs, lhs_index, rhs, rhs_index);
}

__global__ void fill_scores_kernel(const float* scores, std::size_t length,
                                   float* values, int* indices,
                                   std::size_t total) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
  if (index >= total) return;
  if (index < length) {
    values[index] = scores[index];
    indices[index] = static_cast<int>(index);
  } else {
    values[index] = -CUDART_INF_F;
    indices[index] = INT_MAX;
  }
}

__global__ void bitonic_step_kernel(float* values, int* indices, std::size_t total,
                                    unsigned int j, unsigned int k) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
  if (index >= total) return;
  const std::size_t partner = index ^ j;
  if (partner <= index || partner >= total) return;
  const bool ascending = (index & k) == 0;
  if (swap_for_direction(values[index], indices[index], values[partner],
                         indices[partner], ascending)) {
    const float value = values[index];
    values[index] = values[partner];
    values[partner] = value;
    const int token = indices[index];
    indices[index] = indices[partner];
    indices[partner] = token;
  }
}

__global__ void output_kernel(const float* values, const int* indices,
                              std::size_t length, int* output) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
  if (index >= kTopK) return;
  const int token = indices[index];
  output[index] = (token >= 0 && static_cast<std::size_t>(token) < length)
                      ? token
                      : -1;
}

__global__ void block_summary_kernel(const float* scores, std::size_t length,
                                     std::size_t block_count, int summary_mode,
                                     float* values, int* indices,
                                     std::size_t total) {
  const std::size_t block = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
  if (block >= total) return;
  if (block >= block_count) {
    values[block] = -CUDART_INF_F;
    indices[block] = INT_MAX;
    return;
  }
  const std::size_t begin = block * kBlockSize;
  const std::size_t block_end = begin + kBlockSize;
  const std::size_t end = block_end < length ? block_end : length;
  float summary = summary_mode == static_cast<int>(SummaryMode::Max)
                      ? -CUDART_INF_F
                      : 0.0F;
  for (std::size_t token = begin; token < end; ++token) {
    if (summary_mode == static_cast<int>(SummaryMode::Max)) {
      if (better_device(scores[token], static_cast<int>(token), summary,
                        static_cast<int>(begin))) {
        summary = scores[token];
      }
    } else {
      summary += scores[token];
    }
  }
  if (summary_mode == static_cast<int>(SummaryMode::Mean)) {
    summary /= static_cast<float>(end - begin);
  }
  values[block] = summary;
  indices[block] = static_cast<int>(block);
}

__global__ void gather_tokens_kernel(const float* scores, std::size_t length,
                                     const int* block_indices,
                                     std::size_t selected_blocks,
                                     float* values, int* indices,
                                     std::size_t total) {
  const std::size_t slot = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
  if (slot >= total) return;
  const std::size_t capacity = selected_blocks * kBlockSize;
  if (slot >= capacity) {
    values[slot] = -CUDART_INF_F;
    indices[slot] = INT_MAX;
    return;
  }
  const std::size_t selected_block = slot / kBlockSize;
  const std::size_t offset = slot % kBlockSize;
  const int block = block_indices[selected_block];
  const std::size_t token = static_cast<std::size_t>(block) * kBlockSize + offset;
  if (block < 0 || token >= length) {
    values[slot] = -CUDART_INF_F;
    indices[slot] = INT_MAX;
  } else {
    values[slot] = scores[token];
    indices[slot] = static_cast<int>(token);
  }
}

std::size_t next_power_of_two(std::size_t value) {
  std::size_t result = 1;
  while (result < value) result <<= 1;
  return result;
}

int grid_for(std::size_t count) {
  return static_cast<int>((count + kThreads - 1) / kThreads);
}

cudaError_t sort_in_place(float* values, int* indices, std::size_t count,
                          cudaStream_t stream) {
  for (unsigned int k = 2; k <= count; k <<= 1) {
    for (unsigned int j = k >> 1; j > 0; j >>= 1) {
      bitonic_step_kernel<<<grid_for(count), kThreads, 0, stream>>>(
          values, indices, count, j, k);
    }
  }
  return cudaPeekAtLastError();
}

void free_device(void* pointer) noexcept {
  if (pointer != nullptr) cudaFree(pointer);
}

}  // namespace

CudaWorkspace::CudaWorkspace(std::size_t max_context,
                             std::size_t candidate_blocks)
    : max_context_(max_context),
      max_blocks_(checked_block_count(max_context)),
      candidate_capacity_(checked_candidate_count(candidate_blocks)),
      score_sort_size_(next_power_of_two(max_context)),
      block_sort_size_(next_power_of_two(max_blocks_)),
      token_sort_size_(next_power_of_two(candidate_capacity_ * kBlockSize)) {
  cudaError_t error = cudaSuccess;
  error = cudaMalloc(reinterpret_cast<void**>(&score_values_),
                     score_sort_size_ * sizeof(float));
  if (error == cudaSuccess)
    error = cudaMalloc(reinterpret_cast<void**>(&score_indices_),
                       score_sort_size_ * sizeof(int));
  if (error == cudaSuccess)
    error = cudaMalloc(reinterpret_cast<void**>(&block_values_),
                       block_sort_size_ * sizeof(float));
  if (error == cudaSuccess)
    error = cudaMalloc(reinterpret_cast<void**>(&block_indices_),
                       block_sort_size_ * sizeof(int));
  if (error == cudaSuccess)
    error = cudaMalloc(reinterpret_cast<void**>(&token_values_),
                       token_sort_size_ * sizeof(float));
  if (error == cudaSuccess)
    error = cudaMalloc(reinterpret_cast<void**>(&token_indices_),
                       token_sort_size_ * sizeof(int));
  if (error != cudaSuccess) {
    free_device(score_values_);
    free_device(score_indices_);
    free_device(block_values_);
    free_device(block_indices_);
    free_device(token_values_);
    free_device(token_indices_);
    throw std::runtime_error(cudaGetErrorString(error));
  }
}

CudaWorkspace::~CudaWorkspace() {
  free_device(score_values_);
  free_device(score_indices_);
  free_device(block_values_);
  free_device(block_indices_);
  free_device(token_values_);
  free_device(token_indices_);
}

cudaError_t CudaWorkspace::exact(const float* device_scores, std::size_t length,
                                 std::int32_t* device_output,
                                 cudaStream_t stream) noexcept {
  if (device_scores == nullptr || device_output == nullptr || length == 0 ||
      length > max_context_) {
    return cudaErrorInvalidValue;
  }
  fill_scores_kernel<<<grid_for(score_sort_size_), kThreads, 0, stream>>>(
      device_scores, length, score_values_, score_indices_, score_sort_size_);
  cudaError_t error = sort_in_place(score_values_, score_indices_, score_sort_size_,
                                    stream);
  if (error != cudaSuccess) return error;
  output_kernel<<<grid_for(kTopK), kThreads, 0, stream>>>(
      score_values_, score_indices_, length, device_output);
  return cudaPeekAtLastError();
}

cudaError_t CudaWorkspace::two_stage(const float* device_scores,
                                     std::size_t length,
                                     std::int32_t* device_output,
                                     const TwoStageOptions& options,
                                     cudaStream_t stream) noexcept {
  if (device_scores == nullptr || device_output == nullptr || length == 0 ||
      length > max_context_ || options.candidate_blocks == 0 ||
      options.candidate_blocks > candidate_capacity_ ||
      (options.summary_mode != SummaryMode::Max &&
       options.summary_mode != SummaryMode::Mean)) {
    return cudaErrorInvalidValue;
  }
  const std::size_t block_count = (length + kBlockSize - 1) / kBlockSize;
  const std::size_t selected_blocks =
      std::min(options.candidate_blocks, block_count);
  block_summary_kernel<<<grid_for(block_sort_size_), kThreads, 0, stream>>>(
      device_scores, length, block_count, static_cast<int>(options.summary_mode),
      block_values_, block_indices_, block_sort_size_);
  cudaError_t error = sort_in_place(block_values_, block_indices_, block_sort_size_,
                                    stream);
  if (error != cudaSuccess) return error;
  gather_tokens_kernel<<<grid_for(token_sort_size_), kThreads, 0, stream>>>(
      device_scores, length, block_indices_, selected_blocks, token_values_,
      token_indices_, token_sort_size_);
  error = sort_in_place(token_values_, token_indices_, token_sort_size_, stream);
  if (error != cudaSuccess) return error;
  output_kernel<<<grid_for(kTopK), kThreads, 0, stream>>>(
      token_values_, token_indices_, length, device_output);
  return cudaPeekAtLastError();
}

}  // namespace sparse_indexer
