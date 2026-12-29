/*
 * Copyright (c) 2026 Cleanroom Contributors
 * SPDX-License-Identifier: MIT
 */
#include "numa_hugepage_arena.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using numa_hugepage::AllocationMode;
using numa_hugepage::ArenaOptions;
using numa_hugepage::ExpertArena;
using numa_hugepage::ExpertSlot;
using numa_hugepage::PagePolicy;
using numa_hugepage::kHugePage2MiB;
using numa_hugepage::kPage4KiB;

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

ArenaOptions options(std::size_t bytes, PagePolicy policy = PagePolicy::Force4KiB) {
  ArenaOptions result;
  result.max_arena_bytes = bytes;
  result.page_policy = policy;
  return result;
}

void lifecycle() {
  static_assert(!std::is_copy_constructible_v<ExpertSlot>);
  static_assert(!std::is_copy_assignable_v<ExpertSlot>);
  static_assert(std::is_move_constructible_v<ExpertSlot>);
  static_assert(!std::is_copy_constructible_v<ExpertArena>);

  ExpertArena arena(options(2u * kPage4KiB));
  {
    auto first = arena.allocate_slot(1u);
    require(first.has_value(), "first slot was not allocated");
    ExpertSlot moved = std::move(*first);
    require(!first->valid(), "moved-from slot remained valid");
    require(moved.valid(), "moved slot is invalid");
    moved.release();
    moved.release();
    require(!moved.valid(), "released slot remained valid");
  }
  require(arena.used_bytes() == 0u, "slot destructor leaked capacity");
  auto again = arena.allocate_slot(2u * kPage4KiB);
  require(again.has_value(), "released capacity was not reusable");
}

void ceiling() {
  ExpertArena arena(options(2u * kPage4KiB));
  require(arena.capacity_bytes() == 2u * kPage4KiB, "capacity was not page aligned");
  require(!arena.allocate_slot(2u * kPage4KiB + 1u), "ceiling accepted an oversized slot");
  auto slot = arena.allocate_slot(2u * kPage4KiB);
  require(slot.has_value(), "capacity-sized slot was rejected");
  require(!arena.allocate_slot(1u), "hard ceiling was not enforced");
}

void mode_reporting() {
  ExpertArena forced(options(4u * kPage4KiB));
  require(forced.allocation_mode() == AllocationMode::Standard4KiB,
          "forced standard mode was not reported");
  ExpertArena tried(options(4u * kPage4KiB, PagePolicy::TryHugePages));
  require(tried.allocation_mode() == AllocationMode::Standard4KiB ||
              tried.allocation_mode() == AllocationMode::TransparentHugePage2MiB ||
              tried.allocation_mode() == AllocationMode::HugePage2MiB,
          "try mode returned an invalid mode");
  require(!numa_hugepage::allocation_mode_name(tried.allocation_mode()).empty(),
          "mode name was empty");
}

void alignment() {
  ExpertArena arena(options(4u * kHugePage2MiB));
  const auto base = reinterpret_cast<std::uintptr_t>(arena.base_address());
  require(base % kPage4KiB == 0u, "arena base was not 4 KiB aligned");
  auto slot = arena.allocate_slot(kPage4KiB + 1u);
  require(slot.has_value(), "aligned slot allocation failed");
  require(slot->size() == 2u * kPage4KiB, "slot size was not rounded to 4 KiB");
  require(reinterpret_cast<std::uintptr_t>(slot->data()) % kPage4KiB == 0u,
          "slot base was not 4 KiB aligned");
  if (arena.allocation_mode() == AllocationMode::HugePage2MiB ||
      arena.allocation_mode() == AllocationMode::TransparentHugePage2MiB) {
    require(base % kHugePage2MiB == 0u, "huge-page arena base was not 2 MiB aligned");
  }
}

void prefault() {
  ExpertArena arena(options(8u * 1024u * 1024u));
  require(arena.prefault(2u), "prefault reported failure");
  auto slot = arena.allocate_slot(arena.capacity_bytes());
  require(slot.has_value(), "prefault test slot allocation failed");
  auto bytes = slot->view();
  require(bytes.size() == arena.capacity_bytes(), "slot view had the wrong size");
  for (std::size_t index = 0; index < bytes.size(); index += kPage4KiB) {
    bytes[index] = std::byte{0x5a};
  }
  for (std::size_t index = 0; index < bytes.size(); index += kPage4KiB) {
    require(bytes[index] == std::byte{0x5a}, "first-touch write was not readable");
  }
}

void slot_reuse() {
  ExpertArena arena(options(8u * kPage4KiB));
  auto first = arena.allocate_slot(2u * kPage4KiB);
  auto second = arena.allocate_slot(2u * kPage4KiB);
  require(first.has_value() && second.has_value(), "initial slots failed");
  void* old_address = first->data();
  first->release();
  auto reused = arena.allocate_slot(kPage4KiB);
  require(reused.has_value(), "released slot was not reused");
  require(reused->data() == old_address, "free-list did not reuse the first block");
  require(arena.used_bytes() == 3u * kPage4KiB, "used-byte accounting was wrong");
}

void bounds() {
  ExpertArena arena(options(2u * kPage4KiB));
  auto slot = arena.allocate_slot(kPage4KiB);
  require(slot.has_value(), "bounds slot failed");
  require(slot->checked_data(0u, kPage4KiB) != nullptr, "valid range was rejected");
  require(slot->checked_data(kPage4KiB, 0u) != nullptr, "empty end range was rejected");
  require(slot->checked_data(kPage4KiB, 1u) == nullptr, "out-of-bounds range was accepted");
  require(slot->checked_data(kPage4KiB - 1u, 2u) == nullptr, "overflowing range was accepted");
  require(slot->view(kPage4KiB + 1u).empty(), "out-of-bounds view was non-empty");
}

void concurrent_slots() {
  ExpertArena arena(options(64u * kPage4KiB));
  constexpr std::size_t workers = 4u;
  std::vector<std::thread> threads;
  std::vector<unsigned char> succeeded(workers, 0u);
  threads.reserve(workers);
  for (std::size_t index = 0; index < workers; ++index) {
    threads.emplace_back([&, index] {
      auto slot = arena.allocate_slot(4u * kPage4KiB);
      if (slot) {
        std::memset(slot->data(), static_cast<int>(index), slot->size());
        succeeded[index] = 1u;
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  require(std::all_of(succeeded.begin(), succeeded.end(), [](unsigned char value) { return value != 0u; }),
          "concurrent allocation lost a slot");
  require(arena.used_bytes() == 0u, "concurrent slot destructors leaked capacity");
}

void numa_request() {
  ArenaOptions requested = options(2u * kPage4KiB);
  requested.numa_node = 0;
  ExpertArena arena(requested);
  require(arena.requested_numa_node() == 0, "NUMA request was not retained");
  // Binding can be unavailable in an unprivileged container, but the call must
  // leave the arena usable and report a boolean result.
  (void)arena.numa_binding_succeeded();
  require(arena.base_address() != nullptr, "NUMA request lost the allocation");
}

void fixed_slots() {
  ArenaOptions requested = options(16u * kPage4KiB);
  requested.fixed_slot_bytes = 2u * kPage4KiB;
  ExpertArena arena(requested);
  auto first = arena.allocate_slot(1u);
  require(first.has_value() && first->size() == 2u * kPage4KiB,
          "fixed-size mode did not return its configured slot size");
  void* address = first->data();
  first->release();
  auto reused = arena.allocate_slot(2u * kPage4KiB);
  require(reused.has_value() && reused->data() == address, "fixed-size slot was not reused");
  require(!arena.allocate_slot(3u * kPage4KiB), "oversized fixed slot was accepted");
}

void run(const std::string& name) {
  if (name == "lifecycle") lifecycle();
  else if (name == "ceiling") ceiling();
  else if (name == "mode_reporting") mode_reporting();
  else if (name == "alignment") alignment();
  else if (name == "prefault") prefault();
  else if (name == "slot_reuse") slot_reuse();
  else if (name == "bounds") bounds();
  else if (name == "concurrent_slots") concurrent_slots();
  else if (name == "numa_request") numa_request();
  else if (name == "fixed_slots") fixed_slots();
  else throw std::runtime_error("unknown test case");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1) {
      run(argv[1]);
      std::cout << "PASS " << argv[1] << '\n';
      return 0;
    }
    const std::vector<std::string> all = {"lifecycle", "ceiling", "mode_reporting", "alignment",
                                         "prefault", "slot_reuse", "bounds", "concurrent_slots",
                                         "numa_request", "fixed_slots"};
    for (const auto& name : all) {
      run(name);
      std::cout << "PASS " << name << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
