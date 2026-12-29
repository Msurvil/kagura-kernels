// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT

#include "t25/zero_copy_ram_router.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

void run_router(unsigned threads, std::size_t operations) {
  t25::Router router(1, 1, 6U * 1024U * 1024U + 600U * 1024U, threads + 1, 0);
  std::vector<std::byte> source(router.slot_bytes(), std::byte{0x4a});
  (void)router.load(0, 0, t25::Tier::Pinned, source.data(), source.size());
  const auto begin = Clock::now();
  std::vector<std::thread> workers;
  for (unsigned t = 0; t < threads; ++t) {
    workers.emplace_back([&] {
      for (std::size_t i = 0; i < operations; ++i) {
        auto lease = router.lookup(0, 0);
        if (lease) std::atomic_signal_fence(std::memory_order_seq_cst);
      }
    });
  }
  for (auto& worker : workers) worker.join();
  const auto elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
  const double total = static_cast<double>(threads) * operations;
  std::printf("zero-copy  threads=%u  ns/op=%.2f  M ops/s=%.2f\n", threads,
              elapsed * 1.0e9 / total, total / elapsed / 1.0e6);
}

void run_memcpy_baseline(std::size_t operations) {
  constexpr std::size_t slot_bytes = 6U * 1024U * 1024U + 600U * 1024U;
  std::vector<std::byte> source(slot_bytes, std::byte{0x4a});
  std::vector<std::byte> destination(slot_bytes);
  const auto begin = Clock::now();
  for (std::size_t i = 0; i < operations; ++i) {
    std::memcpy(destination.data(), source.data(), slot_bytes);
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
  const auto elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
  std::printf("memcpy baseline  slot=%.2f MiB  ns/op=%.2f  GiB/s=%.2f\n",
              static_cast<double>(slot_bytes) / (1024.0 * 1024.0),
              elapsed * 1.0e9 / static_cast<double>(operations),
              static_cast<double>(slot_bytes) * operations / elapsed / (1024.0 * 1024.0 * 1024.0));
}
}  // namespace

int main() {
  constexpr std::size_t operations = 200000;
  for (unsigned threads : {1U, 2U, 4U}) run_router(threads, operations);
  run_memcpy_baseline(32);
  return 0;
}
