// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT

#include "sparse_indexer/indexer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace allocation_audit {
std::atomic<bool> enabled{false};
std::atomic<std::size_t> count{0};
}

void* operator new(std::size_t size) {
  if (allocation_audit::enabled.load(std::memory_order_relaxed)) {
    allocation_audit::count.fetch_add(1, std::memory_order_relaxed);
  }
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  if (allocation_audit::enabled.load(std::memory_order_relaxed)) {
    allocation_audit::count.fetch_add(1, std::memory_order_relaxed);
  }
  return std::malloc(size == 0 ? 1 : size);
}
void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept {
  return ::operator new(size, tag);
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, const std::nothrow_t&) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, const std::nothrow_t&) noexcept {
  std::free(pointer);
}

namespace {

using sparse_indexer::Backend;
using sparse_indexer::Status;
using sparse_indexer::Workspace;
using sparse_indexer::kTopK;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::vector<std::int32_t> oracle(const std::vector<float>& scores) {
  std::vector<std::int32_t> order(scores.size());
  for (std::size_t index = 0; index < scores.size(); ++index) {
    order[index] = static_cast<std::int32_t>(index);
  }
  std::stable_sort(order.begin(), order.end(), [&scores](std::int32_t lhs,
                                                          std::int32_t rhs) {
    if (scores[static_cast<std::size_t>(lhs)] !=
        scores[static_cast<std::size_t>(rhs)]) {
      return scores[static_cast<std::size_t>(lhs)] >
             scores[static_cast<std::size_t>(rhs)];
    }
    return lhs < rhs;
  });
  order.resize(std::min(order.size(), kTopK));
  return order;
}

void check_exact(std::size_t length, Backend backend) {
  std::vector<float> scores(length);
  std::mt19937 generator(0x51A7u + static_cast<unsigned>(length));
  std::uniform_real_distribution<float> distribution(-20.0F, 20.0F);
  for (float& score : scores) score = distribution(generator);
  for (std::size_t index = 0; index < length; index += 97) {
    scores[index] = 3.0F;  // Exercise deterministic lowest-index ties.
  }
  const auto expected = oracle(scores);
  Workspace workspace(length);
  std::vector<std::int32_t> output(kTopK);
  require(sparse_indexer::exact_top_k(scores.data(), length, output.data(),
                                      workspace, backend) == Status::Success,
          "exact_top_k failed");
  for (std::size_t index = 0; index < expected.size(); ++index) {
    require(output[index] == expected[index], "exact output differs from oracle");
  }
  for (std::size_t index = expected.size(); index < kTopK; ++index) {
    require(output[index] == -1, "exact padding is not -1");
  }
}

void check_parity() {
  constexpr std::size_t length = 4096;
  std::vector<float> scores(length);
  for (std::size_t index = 0; index < length; ++index) {
    scores[index] = static_cast<float>((index * 13) % 19) -
                    static_cast<float>(index % 7) * 0.001F;
  }
  Workspace scalar_workspace(length);
  Workspace avx_workspace(length);
  std::vector<std::int32_t> scalar(kTopK), avx(kTopK);
  require(sparse_indexer::exact_top_k(scores.data(), length, scalar.data(),
                                      scalar_workspace, Backend::Scalar) ==
              Status::Success,
          "scalar parity query failed");
  require(sparse_indexer::exact_top_k(scores.data(), length, avx.data(),
                                      avx_workspace, Backend::AVX2) ==
              Status::Success,
          "AVX2 parity query failed");
  require(scalar == avx, "scalar and AVX2 exact outputs differ");

  sparse_indexer::TwoStageOptions options;
  options.candidate_blocks = 64;
  Workspace scalar_two(length), avx_two(length);
  require(sparse_indexer::two_stage_top_k(scores.data(), length, scalar.data(),
                                          scalar_two, options, Backend::Scalar) ==
              Status::Success,
          "scalar two-stage parity query failed");
  require(sparse_indexer::two_stage_top_k(scores.data(), length, avx.data(),
                                          avx_two, options, Backend::AVX2) ==
              Status::Success,
          "AVX2 two-stage parity query failed");
  require(scalar == avx, "scalar and AVX2 two-stage outputs differ");

  options.summary_mode = sparse_indexer::SummaryMode::Mean;
  require(sparse_indexer::two_stage_top_k(scores.data(), length, scalar.data(),
                                          scalar_two, options, Backend::Scalar) ==
              Status::Success,
          "scalar mean two-stage query failed");
  require(sparse_indexer::two_stage_top_k(scores.data(), length, avx.data(),
                                          avx_two, options, Backend::AVX2) ==
              Status::Success,
          "AVX2 mean two-stage query failed");
  require(scalar == avx, "scalar and AVX2 mean outputs differ");
}

void check_recall() {
  constexpr std::size_t length = 32768;
  std::vector<float> scores(length);
  for (std::size_t index = 0; index < length; ++index) {
    // A Zipf-like decay plus block-local structure keeps the important blocks
    // visible to the coarse maximum summary.
    const float zipf = 12.0F - std::log1p(static_cast<float>(index));
    const float local = static_cast<float>((index * 17) % 101) * 0.0001F;
    scores[index] = zipf + local;
  }
  Workspace workspace(length, 64);
  std::vector<std::int32_t> exact(kTopK), coarse(kTopK);
  require(sparse_indexer::exact_top_k_avx2(scores.data(), length, exact.data(),
                                           workspace) == Status::Success,
          "recall exact query failed");
  sparse_indexer::TwoStageOptions options;
  options.candidate_blocks = 64;
  require(sparse_indexer::two_stage_top_k_avx2(scores.data(), length, coarse.data(),
                                               workspace, options) == Status::Success,
          "recall two-stage query failed");
  std::vector<bool> present(length, false);
  for (std::int32_t index : coarse) {
    if (index >= 0) present[static_cast<std::size_t>(index)] = true;
  }
  std::size_t hits = 0;
  for (std::size_t index = 0; index < kTopK; ++index) {
    if (present[static_cast<std::size_t>(exact[index])]) ++hits;
  }
  const double recall = static_cast<double>(hits) / static_cast<double>(kTopK);
  require(recall > 0.98, "structured two-stage recall is below 98 percent");
  std::cout << "structured recall=" << recall << '\n';
}

void check_padding() {
  constexpr std::size_t length = 17;
  std::vector<float> scores(length);
  for (std::size_t index = 0; index < length; ++index) {
    scores[index] = static_cast<float>(index);
  }
  Workspace workspace(64);
  std::vector<std::int32_t> output(kTopK, 0);
  require(sparse_indexer::two_stage_top_k_scalar(scores.data(), length, output.data(),
                                                 workspace) == Status::Success,
          "short two-stage query failed");
  for (std::size_t index = 0; index < length; ++index) {
    require(output[index] == static_cast<std::int32_t>(length - index - 1),
            "short-context ordering differs");
  }
  for (std::size_t index = length; index < kTopK; ++index) {
    require(output[index] == -1, "short-context padding differs");
  }
}

void check_allocation_free() {
  constexpr std::size_t length = 4096;
  std::vector<float> scores(length, 0.0F);
  for (std::size_t index = 0; index < length; ++index) {
    scores[index] = static_cast<float>((index * 29) % 97);
  }
  Workspace workspace(length, 64);
  std::vector<std::int32_t> output(kTopK);
  sparse_indexer::TwoStageOptions options;
  options.candidate_blocks = 64;
  sparse_indexer::exact_top_k(scores.data(), length, output.data(), workspace);
  sparse_indexer::two_stage_top_k(scores.data(), length, output.data(), workspace,
                                  options, Backend::AVX2);
  allocation_audit::count.store(0, std::memory_order_relaxed);
  allocation_audit::enabled.store(true, std::memory_order_relaxed);
  require(sparse_indexer::exact_top_k(scores.data(), length, output.data(), workspace,
                                      Backend::AVX2) == Status::Success,
          "allocation exact query failed");
  require(sparse_indexer::two_stage_top_k(scores.data(), length, output.data(),
                                          workspace, options, Backend::AVX2) ==
              Status::Success,
          "allocation two-stage query failed");
  allocation_audit::enabled.store(false, std::memory_order_relaxed);
  require(allocation_audit::count.load(std::memory_order_relaxed) == 0,
          "hot path allocated heap memory");
}

void check_external_workspace() {
  constexpr std::size_t length = 512;
  const std::size_t bytes = Workspace::bytes_for(length, 64);
  std::vector<std::uint8_t> arena(bytes + 32);
  // An intentionally offset pointer verifies that Workspace aligns each view
  // inside an application-provided byte arena.
  Workspace workspace(arena.data() + 1, bytes, length, 64);
  std::vector<float> scores(length);
  for (std::size_t index = 0; index < length; ++index) {
    scores[index] = static_cast<float>(index % 37);
  }
  std::vector<std::int32_t> output(kTopK);
  require(sparse_indexer::exact_top_k_scalar(scores.data(), length, output.data(),
                                             workspace) == Status::Success,
          "external workspace query failed");
  require(output.front() == 36 && output[length - 1] == 481 &&
              output.back() == -1,
          "external workspace output differs");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string test = argc > 1 ? argv[1] : "all";
    if (test == "exact_64" || test == "all") check_exact(64, Backend::Scalar);
    if (test == "exact_512" || test == "all") check_exact(512, Backend::Scalar);
    if (test == "exact_4096" || test == "all") check_exact(4096, Backend::AVX2);
    if (test == "exact_32768" || test == "all") check_exact(32768, Backend::AVX2);
    if (test == "parity" || test == "all") check_parity();
    if (test == "recall" || test == "all") check_recall();
    if (test == "padding" || test == "all") check_padding();
    if (test == "allocation" || test == "all") check_allocation_free();
    if (test == "external" || test == "all") check_external_workspace();
    if (test == "all") return 0;
    if (test != "exact_64" && test != "exact_512" && test != "exact_4096" &&
        test != "exact_32768" && test != "parity" && test != "recall" &&
        test != "padding" && test != "allocation" && test != "external") {
      std::cerr << "unknown test: " << test << '\n';
      return 2;
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
