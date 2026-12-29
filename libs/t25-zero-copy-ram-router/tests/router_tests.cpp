// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT

#include "t25/zero_copy_ram_router.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <future>
#include <random>
#include <string>
#include <thread>
#include <vector>

using t25::ErrorCode;
using t25::ExpertLease;
using t25::Router;
using t25::RouterConfig;
using t25::Tier;

namespace {

void check(bool value, const char* message) {
  if (!value) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::abort();
  }
}

std::vector<std::byte> pattern(std::size_t bytes, std::uint8_t value) {
  std::vector<std::byte> result(bytes);
  std::fill(result.begin(), result.end(), std::byte{value});
  return result;
}

void pointer_identity() {
  Router router(1, 2, 256, 1, 1);
  auto t1 = pattern(256, 0x11);
  auto t25 = pattern(256, 0x22);
  check(router.load(0, 0, Tier::Pinned, t1.data(), t1.size()), "load t1");
  check(router.load(0, 1, Tier::Pageable, t25.data(), t25.size()), "load t25");
  const std::size_t copied = router.bytes_copied();
  auto a = router.lookup(0, 0);
  auto b = router.lookup(0, 1);
  check(a && b, "resident lookup");
  check(router.slot_occupied(a.slot_id) && router.slot_occupied(b.slot_id), "occupancy bits set");
  check(a.data == router.slot_data(a.slot_id), "t1 pointer identity");
  check(b.data == router.slot_data(b.slot_id), "t25 pointer identity");
  check(a.tier == Tier::Pinned && b.tier == Tier::Pageable, "tier identity");
  check(std::memcmp(a.data, t1.data(), t1.size()) == 0, "t1 bytes");
  check(std::memcmp(b.data, t25.data(), t25.size()) == 0, "t25 bytes");
  a.reset();
  b.reset();
  check(router.occupancy_word(0) == 0, "occupancy bits clear");
  check(router.bytes_copied() == copied, "lookup copied no bytes");
  check(router.promote(0, 1) && router.demote(0, 1), "logical tier changes");
  check(router.bytes_copied() == copied && router.preferred_tier(0, 1) == Tier::Pageable,
        "logical changes copy no bytes");
  check(router.verify_invariants().ok(), "pointer invariants");
}

void lease_eviction_barrier() {
  Router router(1, 2, 128, 1, 0);
  auto bytes = pattern(128, 0x5a);
  check(router.load(0, 0, Tier::Pinned, bytes.data(), bytes.size()), "barrier load");
  auto lease = router.lookup(0, 0);
  check(lease, "barrier lease");
  check(router.evict_one(Tier::Pinned).code == ErrorCode::AllSlotsPinned,
        "leased slot cannot evict");
  check(std::memcmp(lease.data, bytes.data(), bytes.size()) == 0, "lease remains valid");
  lease.reset();
  check(router.evict_one(Tier::Pinned), "evict after release");
  check(!router.lookup(0, 0), "evicted lookup misses");
}

void all_slots_pinned() {
  Router router(1, 3, 64, 1, 1);
  auto bytes = pattern(64, 0x31);
  check(router.load(0, 0, Tier::Pinned, bytes.data(), bytes.size()), "pinned load");
  check(router.load(0, 1, Tier::Pageable, bytes.data(), bytes.size()), "ram load");
  auto a = router.lookup(0, 0);
  auto b = router.lookup(0, 1);
  check(router.load(0, 2, Tier::Pinned, bytes.data(), bytes.size()).code == ErrorCode::AllSlotsPinned,
        "all pinned error");
  a.reset();
  b.reset();
}

void generation_aba() {
  Router router(1, 2, 64, 1, 0);
  auto first = pattern(64, 0x10);
  auto second = pattern(64, 0x20);
  check(router.load(0, 0, Tier::Pinned, first.data(), first.size()), "aba first");
  auto old = router.lookup(0, 0);
  const auto old_generation = old.generation;
  old.reset();
  check(router.evict_one(Tier::Pinned), "aba eviction");
  check(router.load(0, 1, Tier::Pinned, second.data(), second.size()), "aba replacement");
  auto replacement = router.lookup(0, 1);
  check(replacement && replacement.generation > old_generation, "generation advanced");
  check(!router.lookup(0, 0), "old key absent");
  replacement.reset();
}

void hot_lookup() {
  Router router(1, 1, 64, 1, 0);
  auto bytes = pattern(64, 0x44);
  check(router.load(0, 0, Tier::Pinned, bytes.data(), bytes.size()), "hot load");
  const auto before = router.bytes_copied();
  for (int i = 0; i < 100000; ++i) {
    auto lease = router.lookup(0, 0);
    check(lease && lease.data == router.slot_data(lease.slot_id), "hot lease");
  }
  check(router.bytes_copied() == before && router.copy_operations() == 1, "hot no copies");
  check(router.active_leases() == 0, "hot no leaked lease");
}

void contention_stress() {
  constexpr std::size_t bytes = 128;
  Router router(1, 1, bytes, 1, 1);
  auto payload = pattern(bytes, 0x6d);
  check(router.load(0, 0, Tier::Pinned, payload.data(), payload.size()), "stress load");
  std::atomic<bool> start{false};
  std::atomic<bool> failed{false};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&] {
      while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
      for (int i = 0; i < 200000; ++i) {
        auto lease = router.lookup(0, 0);
        if (lease) {
          for (std::size_t j = 0; j < bytes; ++j) {
            if (lease.data[j] != std::byte{0x6d}) failed.store(true, std::memory_order_relaxed);
          }
        }
      }
    });
  }
  std::vector<std::thread> churn;
  for (int t = 0; t < 2; ++t) {
    churn.emplace_back([&] {
      while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
      for (int i = 0; i < 200000; ++i) {
        (void)router.evict_one(Tier::Pinned);
        (void)router.load(0, 0, Tier::Pinned, payload.data(), payload.size());
      }
    });
  }
  start.store(true, std::memory_order_release);
  for (auto& thread : readers) thread.join();
  for (auto& thread : churn) thread.join();
  check(!failed.load(std::memory_order_relaxed), "stress checksum");
  check(router.active_leases() == 0, "stress no leaked leases");
  check(router.occupancy_word(0) == 0, "stress occupancy clear");
  check(router.verify_invariants().ok(), "stress invariants");
}

void invariant_audit() {
  Router router(2, 3, 32, 2, 2);
  auto bytes = pattern(32, 0x7e);
  for (std::uint32_t e = 0; e < 4; ++e) {
    check(router.load(e / 3, e % 3, e % 2 == 0 ? Tier::Pinned : Tier::Pageable, bytes.data(),
                      bytes.size()),
          "audit load");
  }
  const auto inv = router.verify_invariants();
  check(inv.slot_conservation && inv.unique_residency && inv.zero_leaked_leases,
        "audit conservation");
  check(inv.free_slots == 0 && inv.t1_resident == 2 && inv.t25_resident == 2,
        "audit counts");
}

void external_arenas() {
  std::vector<std::byte> t1(128), t25(128);
  std::fill(t1.begin(), t1.end(), std::byte{0x12});
  std::fill(t25.begin(), t25.end(), std::byte{0x34});
  Router router(t1.data(), t1.size(), t25.data(), t25.size(), 1, 2, 64, 2, 2);
  check(router.install(0, 0, Tier::Pinned, 1), "external t1 install");
  check(router.install(0, 1, Tier::Pageable, 3), "external t25 install");
  auto a = router.lookup(0, 0);
  auto b = router.lookup(0, 1);
  check(a.data == t1.data() + 64 && b.data == t25.data() + 64, "external pointer identity");
  check(router.bytes_copied() == 0, "external zero copies");

  t25::PinnedPool owned_t1(1, 64);
  t25::RamPool owned_t25(1, 64);
  std::fill(owned_t1.base(), owned_t1.base() + 64, std::byte{0x56});
  std::fill(owned_t25.base(), owned_t25.base() + 64, std::byte{0x78});
  Router owned_router(owned_t1, owned_t25, 1, 2);
  check(owned_router.install(0, 0, Tier::Pinned), "owned t1 install");
  check(owned_router.install(0, 1, Tier::Pageable), "owned t25 install");
  auto owned_a = owned_router.lookup(0, 0);
  auto owned_b = owned_router.lookup(0, 1);
  check(owned_a.data == owned_t1.base() && owned_b.data == owned_t25.base(),
        "owned pool pointer identity");
  check(owned_router.bytes_copied() == 0, "owned pools zero copies");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string name(argv[1]);
  if (name == "pointer_identity") pointer_identity();
  else if (name == "lease_eviction_barrier") lease_eviction_barrier();
  else if (name == "all_slots_pinned") all_slots_pinned();
  else if (name == "generation_aba") generation_aba();
  else if (name == "hot_lookup") hot_lookup();
  else if (name == "contention_stress") contention_stress();
  else if (name == "invariant_audit") invariant_audit();
  else if (name == "external_arenas") external_arenas();
  else return 3;
  return 0;
}
