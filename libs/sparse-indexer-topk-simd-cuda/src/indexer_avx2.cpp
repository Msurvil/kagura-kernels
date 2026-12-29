// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT

#include "indexer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>

namespace sparse_indexer::detail {

void compute_block_summaries_avx2(const float* scores, std::size_t length,
                                  SummaryMode mode, float* summaries) noexcept {
  const std::size_t block_count =
      (length + sparse_indexer::kBlockSize - 1) / sparse_indexer::kBlockSize;
  const __m256 ones = _mm256_set1_ps(1.0F);
  const __m256 negative_infinity =
      _mm256_set1_ps(-std::numeric_limits<float>::infinity());
  for (std::size_t block = 0; block < block_count; ++block) {
    const std::size_t begin = block * sparse_indexer::kBlockSize;
    const std::size_t end = std::min(begin + sparse_indexer::kBlockSize, length);
    const std::size_t vector_end = begin + ((end - begin) / 8) * 8;
    bool has_nan = false;
    __m256 accumulator = mode == SummaryMode::Max
                             ? negative_infinity
                             : _mm256_setzero_ps();
    for (std::size_t index = begin; index < vector_end; index += 8) {
      const __m256 values = _mm256_loadu_ps(scores + index);
      if (_mm256_movemask_ps(_mm256_cmp_ps(values, values, _CMP_UNORD_Q)) != 0) {
        has_nan = true;
      }
      if (mode == SummaryMode::Max) {
        accumulator = _mm256_max_ps(accumulator, values);
      } else {
        // FMA is intentionally used for the AVX2 mean path. Multiplication by
        // one keeps the operation exact while exercising the fused datapath.
        accumulator = _mm256_fmadd_ps(values, ones, accumulator);
      }
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, accumulator);
    float value = mode == SummaryMode::Max
                      ? -std::numeric_limits<float>::infinity()
                      : 0.0F;
    for (float lane : lanes) {
      if (mode == SummaryMode::Max) {
        value = std::max(value, lane);
      } else {
        value += lane;
      }
    }
    for (std::size_t index = vector_end; index < end; ++index) {
      has_nan = has_nan || std::isnan(scores[index]);
      if (mode == SummaryMode::Max) {
        value = std::max(value, scores[index]);
      } else {
        value += scores[index];
      }
    }
    if (mode == SummaryMode::Max && has_nan) {
      value = -std::numeric_limits<float>::infinity();
      for (std::size_t index = begin; index < end; ++index) {
        const float candidate = scores[index];
        if (!std::isnan(candidate) &&
            (candidate != value ? candidate > value : false)) {
          value = candidate;
        }
      }
    }
    if (mode == SummaryMode::Mean) {
      value /= static_cast<float>(end - begin);
    }
    summaries[block] = value;
  }
}

}  // namespace sparse_indexer::detail
