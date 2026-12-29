// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT

#include "sparse_indexer/indexer.hpp"

#include "indexer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>

namespace sparse_indexer {
namespace {

constexpr std::size_t kAlignment = alignof(std::max_align_t);

std::size_t checked_block_count(std::size_t max_context) {
  if (max_context == 0 || max_context > kMaximumContextLength) {
    throw std::invalid_argument("invalid sparse indexer context length");
  }
  return (max_context + kBlockSize - 1) / kBlockSize;
}

std::size_t aligned_offset(std::size_t offset, std::size_t alignment) noexcept {
  const std::size_t remainder = offset % alignment;
  return remainder == 0 ? offset : offset + alignment - remainder;
}

std::size_t layout_bytes(std::size_t max_context,
                         std::size_t candidate_blocks) noexcept {
  (void)candidate_blocks;
  const std::size_t max_blocks = (max_context + kBlockSize - 1) / kBlockSize;
  std::size_t offset = 0;
  offset = aligned_offset(offset, alignof(std::int32_t));
  offset += max_context * sizeof(std::int32_t);  // exact ordering
  offset = aligned_offset(offset, alignof(std::int32_t));
  offset += max_context * sizeof(std::int32_t);  // selected token ordering
  offset = aligned_offset(offset, alignof(std::int32_t));
  offset += max_blocks * sizeof(std::int32_t);  // block ordering
  offset = aligned_offset(offset, alignof(float));
  offset += max_blocks * sizeof(float);         // block summaries
  // The extra alignment permits an arbitrary caller-provided byte buffer.
  return offset + kAlignment;
}

std::uint8_t* align_pointer(std::uint8_t* pointer, std::size_t alignment) noexcept {
  const auto address = reinterpret_cast<std::uintptr_t>(pointer);
  const std::size_t remainder = address % alignment;
  return pointer + (remainder == 0 ? 0 : alignment - remainder);
}

template <typename T>
T* take_array(std::uint8_t*& cursor, std::uint8_t* end, std::size_t count) {
  cursor = align_pointer(cursor, alignof(T));
  const std::size_t bytes = count * sizeof(T);
  if (cursor > end || bytes > static_cast<std::size_t>(end - cursor)) {
    return nullptr;
  }
  T* result = reinterpret_cast<T*>(cursor);
  cursor += bytes;
  return result;
}

bool better_score(float lhs, std::int32_t lhs_index, float rhs,
                  std::int32_t rhs_index) noexcept {
  const bool lhs_nan = std::isnan(lhs);
  const bool rhs_nan = std::isnan(rhs);
  if (lhs_nan != rhs_nan) {
    return !lhs_nan;
  }
  if (!lhs_nan && lhs != rhs) {
    return lhs > rhs;
  }
  return lhs_index < rhs_index;
}

void compute_block_summaries_scalar(const float* scores, std::size_t length,
                                    SummaryMode mode, float* summaries) noexcept {
  const std::size_t block_count = (length + kBlockSize - 1) / kBlockSize;
  for (std::size_t block = 0; block < block_count; ++block) {
    const std::size_t begin = block * kBlockSize;
    const std::size_t end = std::min(begin + kBlockSize, length);
    float summary = mode == SummaryMode::Max
                        ? -std::numeric_limits<float>::infinity()
                        : 0.0F;
    if (mode == SummaryMode::Max) {
      for (std::size_t index = begin; index < end; ++index) {
        const float value = scores[index];
        if (better_score(value, static_cast<std::int32_t>(index), summary,
                         static_cast<std::int32_t>(begin))) {
          summary = value;
        }
      }
    } else {
      // Keep the scalar reduction order equal to the AVX2 lane reduction. This
      // makes mean summaries bitwise stable across backends near a block tie.
      float lanes[8]{};
      const std::size_t vector_end = begin + ((end - begin) / 8) * 8;
      for (std::size_t lane = 0; lane < 8; ++lane) {
        for (std::size_t index = begin + lane; index < vector_end; index += 8) {
          lanes[lane] += scores[index];
        }
      }
      for (float lane : lanes) summary += lane;
      for (std::size_t index = vector_end; index < end; ++index) {
        summary += scores[index];
      }
      summary /= static_cast<float>(end - begin);
    }
    summaries[block] = summary;
  }
}

}  // namespace

const char* status_string(Status status) noexcept {
  switch (status) {
    case Status::Success:
      return "success";
    case Status::InvalidArgument:
      return "invalid argument";
    case Status::WorkspaceTooSmall:
      return "workspace too small";
  }
  return "unknown status";
}

std::size_t Workspace::bytes_for(std::size_t max_context,
                                 std::size_t candidate_blocks) noexcept {
  if (max_context == 0 || max_context > kMaximumContextLength ||
      candidate_blocks == 0 ||
      candidate_blocks > kMaximumContextLength / kBlockSize) {
    return 0;
  }
  return layout_bytes(max_context, candidate_blocks);
}

Workspace::Workspace(std::size_t max_context, std::size_t candidate_blocks)
    : max_context_(max_context),
      max_blocks_(checked_block_count(max_context)),
      candidate_capacity_(candidate_blocks) {
  if (candidate_blocks == 0 ||
      candidate_blocks > kMaximumContextLength / kBlockSize) {
    throw std::invalid_argument("invalid sparse indexer workspace dimensions");
  }
  const std::size_t bytes = bytes_for(max_context_, candidate_capacity_);
  owned_storage_ = new std::uint8_t[bytes];
  bind_storage(owned_storage_, bytes);
}

Workspace::Workspace(void* buffer, std::size_t buffer_bytes,
                     std::size_t max_context, std::size_t candidate_blocks)
    : max_context_(max_context),
      max_blocks_(checked_block_count(max_context)),
      candidate_capacity_(candidate_blocks) {
  if (buffer == nullptr || candidate_blocks == 0 ||
      candidate_blocks > kMaximumContextLength / kBlockSize) {
    throw std::invalid_argument("invalid sparse indexer workspace dimensions");
  }
  bind_storage(buffer, buffer_bytes);
}

Workspace::~Workspace() { release(); }

Workspace::Workspace(Workspace&& other) noexcept
    : storage_(other.storage_),
      storage_bytes_(other.storage_bytes_),
      max_context_(other.max_context_),
      max_blocks_(other.max_blocks_),
      candidate_capacity_(other.candidate_capacity_),
      order_(other.order_),
      token_order_(other.token_order_),
      block_order_(other.block_order_),
      summaries_(other.summaries_),
      owned_storage_(other.owned_storage_) {
  other.storage_ = nullptr;
  other.storage_bytes_ = 0;
  other.order_ = nullptr;
  other.token_order_ = nullptr;
  other.block_order_ = nullptr;
  other.summaries_ = nullptr;
  other.owned_storage_ = nullptr;
}

Workspace& Workspace::operator=(Workspace&& other) noexcept {
  if (this != &other) {
    release();
    storage_ = other.storage_;
    storage_bytes_ = other.storage_bytes_;
    max_context_ = other.max_context_;
    max_blocks_ = other.max_blocks_;
    candidate_capacity_ = other.candidate_capacity_;
    order_ = other.order_;
    token_order_ = other.token_order_;
    block_order_ = other.block_order_;
    summaries_ = other.summaries_;
    owned_storage_ = other.owned_storage_;
    other.storage_ = nullptr;
    other.storage_bytes_ = 0;
    other.order_ = nullptr;
    other.token_order_ = nullptr;
    other.block_order_ = nullptr;
    other.summaries_ = nullptr;
    other.owned_storage_ = nullptr;
  }
  return *this;
}

void Workspace::bind_storage(void* buffer, std::size_t buffer_bytes) {
  auto* begin = static_cast<std::uint8_t*>(buffer);
  auto* cursor = begin;
  auto* end = begin + buffer_bytes;
  order_ = take_array<std::int32_t>(cursor, end, max_context_);
  token_order_ = take_array<std::int32_t>(cursor, end, max_context_);
  block_order_ = take_array<std::int32_t>(cursor, end, max_blocks_);
  summaries_ = take_array<float>(cursor, end, max_blocks_);
  if (order_ == nullptr || token_order_ == nullptr || block_order_ == nullptr ||
      summaries_ == nullptr) {
    order_ = nullptr;
    token_order_ = nullptr;
    block_order_ = nullptr;
    summaries_ = nullptr;
    if (owned_storage_ != nullptr) {
      delete[] static_cast<std::uint8_t*>(owned_storage_);
      owned_storage_ = nullptr;
    }
    throw std::invalid_argument("workspace buffer is too small");
  }
  storage_ = begin;
  storage_bytes_ = buffer_bytes;
}

void Workspace::release() noexcept {
  if (owned_storage_ != nullptr) {
    delete[] static_cast<std::uint8_t*>(owned_storage_);
  }
  owned_storage_ = nullptr;
  storage_ = nullptr;
  storage_bytes_ = 0;
  order_ = nullptr;
  token_order_ = nullptr;
  block_order_ = nullptr;
  summaries_ = nullptr;
}

Status exact_top_k(const float* scores, std::size_t length, std::int32_t* output,
                   Workspace& workspace, Backend backend) noexcept {
  if (scores == nullptr || output == nullptr || length == 0 ||
      length > workspace.max_context_) {
    return Status::InvalidArgument;
  }
  for (std::size_t index = 0; index < length; ++index) {
    workspace.order_[index] = static_cast<std::int32_t>(index);
  }
  std::sort(workspace.order_, workspace.order_ + length,
            [scores](std::int32_t lhs, std::int32_t rhs) noexcept {
              return better_score(scores[lhs], lhs, scores[rhs], rhs);
            });
  const std::size_t valid = std::min(length, kTopK);
  for (std::size_t index = 0; index < valid; ++index) {
    output[index] = workspace.order_[index];
  }
  for (std::size_t index = valid; index < kTopK; ++index) {
    output[index] = -1;
  }
  (void)backend;
  return Status::Success;
}

Status two_stage_top_k(const float* scores, std::size_t length,
                       std::int32_t* output, Workspace& workspace,
                       const TwoStageOptions& options, Backend backend) noexcept {
  if (scores == nullptr || output == nullptr || length == 0 ||
      length > workspace.max_context_ || options.candidate_blocks == 0 ||
      options.candidate_blocks > workspace.candidate_capacity_ ||
      (options.summary_mode != SummaryMode::Max &&
       options.summary_mode != SummaryMode::Mean)) {
    return options.candidate_blocks > workspace.candidate_capacity_
               ? Status::WorkspaceTooSmall
               : Status::InvalidArgument;
  }
  const std::size_t block_count = (length + kBlockSize - 1) / kBlockSize;
  if (backend == Backend::AVX2 && options.summary_mode == SummaryMode::Max) {
    detail::compute_block_summaries_avx2(scores, length, options.summary_mode,
                                         workspace.summaries_);
  } else {
    compute_block_summaries_scalar(scores, length, options.summary_mode,
                                   workspace.summaries_);
  }
  for (std::size_t block = 0; block < block_count; ++block) {
    workspace.block_order_[block] = static_cast<std::int32_t>(block);
  }
  std::sort(workspace.block_order_, workspace.block_order_ + block_count,
            [&workspace](std::int32_t lhs, std::int32_t rhs) noexcept {
              return better_score(workspace.summaries_[lhs], lhs,
                                  workspace.summaries_[rhs], rhs);
            });
  const std::size_t selected_blocks =
      std::min(options.candidate_blocks, block_count);
  std::size_t selected_tokens = 0;
  for (std::size_t candidate = 0; candidate < selected_blocks; ++candidate) {
    const std::size_t block =
        static_cast<std::size_t>(workspace.block_order_[candidate]);
    const std::size_t begin = block * kBlockSize;
    const std::size_t end = std::min(begin + kBlockSize, length);
    for (std::size_t token = begin; token < end; ++token) {
      workspace.token_order_[selected_tokens++] = static_cast<std::int32_t>(token);
    }
  }
  std::sort(workspace.token_order_, workspace.token_order_ + selected_tokens,
            [scores](std::int32_t lhs, std::int32_t rhs) noexcept {
              return better_score(scores[lhs], lhs, scores[rhs], rhs);
            });
  const std::size_t valid = std::min(selected_tokens, kTopK);
  for (std::size_t index = 0; index < valid; ++index) {
    output[index] = workspace.token_order_[index];
  }
  for (std::size_t index = valid; index < kTopK; ++index) {
    output[index] = -1;
  }
  return Status::Success;
}

}  // namespace sparse_indexer
