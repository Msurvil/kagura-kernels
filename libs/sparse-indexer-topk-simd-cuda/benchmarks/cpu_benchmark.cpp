// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT

#include "sparse_indexer/indexer.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
  using clock = std::chrono::steady_clock;
  for (const std::size_t length : {std::size_t{32768}, std::size_t{65536},
                                   std::size_t{131072}}) {
    std::vector<float> scores(length);
    for (std::size_t index = 0; index < length; ++index) {
      scores[index] = 8.0F - 0.25F * static_cast<float>(index % 4096) -
                      0.00001F * static_cast<float>(index);
    }
    sparse_indexer::Workspace workspace(length, 64);
    sparse_indexer::TwoStageOptions options;
    options.candidate_blocks = 64;
    std::vector<std::int32_t> output(sparse_indexer::kTopK);
    constexpr int iterations = 8;
    const auto begin = clock::now();
    for (int iteration = 0; iteration < iterations; ++iteration) {
      (void)sparse_indexer::two_stage_top_k_avx2(
          scores.data(), length, output.data(), workspace, options);
    }
    const auto end = clock::now();
    const double microseconds =
        std::chrono::duration<double, std::micro>(end - begin).count() /
        static_cast<double>(iterations);
    std::cout << "CPU AVX2 two-stage L=" << length << " latency_us="
              << std::fixed << std::setprecision(2) << microseconds << '\n';
  }
  return 0;
}
