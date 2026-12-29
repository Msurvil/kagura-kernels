// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace sparse_indexer {

inline constexpr std::size_t kBlockSize = 64;
inline constexpr std::size_t kTopK = 2048;
inline constexpr std::size_t kDefaultCandidateBlocks = 64;
inline constexpr std::size_t kMaximumContextLength = 131072;
inline constexpr std::size_t block_size = kBlockSize;
inline constexpr std::size_t top_k = kTopK;

enum class Backend : std::uint8_t { Scalar = 0, AVX2 = 1 };
enum class SummaryMode : std::uint8_t { Max = 0, Mean = 1 };

enum class Status : std::uint8_t {
  Success = 0,
  InvalidArgument,
  WorkspaceTooSmall,
};

const char* status_string(Status status) noexcept;

struct TwoStageOptions {
  std::size_t candidate_blocks = kDefaultCandidateBlocks;
  SummaryMode summary_mode = SummaryMode::Max;
};

// Workspace owns its storage when constructed with the size constructor. The
// buffer constructor is useful when an application manages a long-lived arena.
// Both forms are allocated only during setup. Query functions do not allocate.
class Workspace final {
 public:
  static std::size_t bytes_for(std::size_t max_context,
                               std::size_t candidate_blocks =
                                   kDefaultCandidateBlocks) noexcept;

  explicit Workspace(std::size_t max_context,
                     std::size_t candidate_blocks =
                         kDefaultCandidateBlocks);
  Workspace(void* buffer, std::size_t buffer_bytes, std::size_t max_context,
            std::size_t candidate_blocks = kDefaultCandidateBlocks);
  ~Workspace();

  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  Workspace(Workspace&& other) noexcept;
  Workspace& operator=(Workspace&& other) noexcept;

  std::size_t max_context() const noexcept { return max_context_; }
  std::size_t candidate_capacity() const noexcept { return candidate_capacity_; }
  std::size_t max_blocks() const noexcept { return max_blocks_; }

 private:
  friend Status exact_top_k(const float*, std::size_t, std::int32_t*, Workspace&,
                            Backend) noexcept;
  friend Status two_stage_top_k(const float*, std::size_t, std::int32_t*,
                                Workspace&, const TwoStageOptions&, Backend) noexcept;

  void bind_storage(void* buffer, std::size_t buffer_bytes);
  void release() noexcept;

  std::uint8_t* storage_ = nullptr;
  std::size_t storage_bytes_ = 0;
  std::size_t max_context_ = 0;
  std::size_t max_blocks_ = 0;
  std::size_t candidate_capacity_ = 0;
  std::int32_t* order_ = nullptr;
  std::int32_t* token_order_ = nullptr;
  std::int32_t* block_order_ = nullptr;
  float* summaries_ = nullptr;
  void* owned_storage_ = nullptr;
};

// Every call writes exactly kTopK indices. Entries after length are -1. Valid
// entries are ordered by decreasing score and then increasing token index.
Status exact_top_k(const float* scores, std::size_t length, std::int32_t* output,
                   Workspace& workspace, Backend backend = Backend::Scalar) noexcept;

Status two_stage_top_k(const float* scores, std::size_t length,
                       std::int32_t* output, Workspace& workspace,
                       const TwoStageOptions& options = {},
                       Backend backend = Backend::Scalar) noexcept;

inline Status exact_top_k_scalar(const float* scores, std::size_t length,
                                 std::int32_t* output, Workspace& workspace) noexcept {
  return exact_top_k(scores, length, output, workspace, Backend::Scalar);
}

inline Status exact_top_k_avx2(const float* scores, std::size_t length,
                               std::int32_t* output, Workspace& workspace) noexcept {
  return exact_top_k(scores, length, output, workspace, Backend::AVX2);
}

inline Status two_stage_top_k_scalar(const float* scores, std::size_t length,
                                     std::int32_t* output,
                                     Workspace& workspace,
                                     const TwoStageOptions& options = {}) noexcept {
  return two_stage_top_k(scores, length, output, workspace, options,
                         Backend::Scalar);
}

inline Status two_stage_top_k_avx2(const float* scores, std::size_t length,
                                   std::int32_t* output, Workspace& workspace,
                                   const TwoStageOptions& options = {}) noexcept {
  return two_stage_top_k(scores, length, output, workspace, options,
                         Backend::AVX2);
}

}  // namespace sparse_indexer
