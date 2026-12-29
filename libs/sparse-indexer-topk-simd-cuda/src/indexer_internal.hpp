// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "sparse_indexer/indexer.hpp"

namespace sparse_indexer::detail {

void compute_block_summaries_avx2(const float* scores, std::size_t length,
                                  SummaryMode mode, float* summaries) noexcept;

}  // namespace sparse_indexer::detail
