/*
 * Copyright (c) 2026 Cleanroom Contributors
 * SPDX-License-Identifier: MIT
 */
#include "numa_hugepage_arena.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using numa_hugepage::AllocationMode;
using numa_hugepage::ArenaOptions;
using numa_hugepage::ExpertArena;
using numa_hugepage::ExpertSlot;
using numa_hugepage::PagePolicy;
using numa_hugepage::kPage4KiB;

namespace {

struct Arguments {
  std::size_t size_mb = 512u;
  std::size_t reads = 2'000'000u;
  std::size_t threads = 0u;
  std::size_t slot_kb = 64u;
};

[[nodiscard]] bool parse_size(std::string_view text, std::size_t* value) {
  if (text.empty()) return false;
  std::size_t parsed = 0;
  for (const char character : text) {
    if (character < '0' || character > '9') return false;
    const auto digit = static_cast<std::size_t>(character - '0');
    if (parsed > (std::numeric_limits<std::size_t>::max() - digit) / 10u) return false;
    parsed = parsed * 10u + digit;
  }
  *value = parsed;
  return true;
}

[[nodiscard]] bool parse_arguments(int argc, char** argv, Arguments* arguments) {
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    auto read_value = [&](std::string_view prefix, std::size_t* destination) {
      return argument.starts_with(prefix) && parse_size(argument.substr(prefix.size()), destination);
    };
    if (read_value("--size-mb=", &arguments->size_mb)) {
      continue;
    }
    if (read_value("--reads=", &arguments->reads)) {
      continue;
    }
    if (read_value("--threads=", &arguments->threads)) {
      continue;
    }
    if (read_value("--slot-kb=", &arguments->slot_kb)) {
      continue;
    }
    auto read_separate_value = [&](std::string_view option, std::size_t* destination) {
      if (argument != option || index + 1 >= argc) {
        return false;
      }
      ++index;
      return parse_size(argv[index], destination);
    };
    if (read_separate_value("--size-mb", &arguments->size_mb) ||
        read_separate_value("--reads", &arguments->reads) ||
        read_separate_value("--threads", &arguments->threads) ||
        read_separate_value("--slot-kb", &arguments->slot_kb)) {
      continue;
    }
    if (argument == "--help" || argument == "-h") {
      std::cout << "Usage: bench_hugepage_arena [--size-mb=N] [--reads=N] [--threads=N] [--slot-kb=N]\n";
      return false;
    }
    std::cerr << "Unknown or invalid option: " << argument << '\n';
    return false;
  }
  return arguments->size_mb != 0u && arguments->reads != 0u && arguments->slot_kb != 0u;
}

struct Measurement {
  double gb_per_second = 0.0;
  double ns_per_read = 0.0;
  std::uint64_t checksum = 0;
};

Measurement measure(ExpertArena& arena, std::vector<ExpertSlot>& slots, std::size_t reads) {
  std::mt19937_64 generator(0x6e756d615f617265ULL);
  std::uniform_int_distribution<std::size_t> slot_distribution(0u, slots.size() - 1u);
  const std::size_t words_per_slot = slots.front().size() / sizeof(std::uint64_t);
  std::uniform_int_distribution<std::size_t> word_distribution(0u, words_per_slot - 1u);
  volatile std::uint64_t checksum = 0u;
  const auto begin = std::chrono::steady_clock::now();
  for (std::size_t index = 0; index < reads; ++index) {
    const auto slot_index = slot_distribution(generator);
    const auto word_index = word_distribution(generator);
    const auto* address = static_cast<const std::byte*>(slots[slot_index].checked_data(
        word_index * sizeof(std::uint64_t), sizeof(std::uint64_t)));
    std::uint64_t value = 0u;
    std::memcpy(&value, address, sizeof(value));
    checksum ^= value;
  }
  const auto end = std::chrono::steady_clock::now();
  const double seconds = std::chrono::duration<double>(end - begin).count();
  Measurement result;
  result.gb_per_second = (static_cast<double>(reads) * sizeof(std::uint64_t) / 1.0e9) / seconds;
  result.ns_per_read = seconds * 1.0e9 / static_cast<double>(reads);
  result.checksum = checksum;
  (void)arena;
  return result;
}

Measurement run_case(PagePolicy policy, std::size_t bytes, std::size_t slot_bytes,
                     std::size_t reads, std::size_t threads) {
  ArenaOptions options;
  options.max_arena_bytes = bytes;
  options.page_policy = policy;
  ExpertArena arena(options);
  std::vector<ExpertSlot> slots;
  for (;;) {
    auto slot = arena.allocate_slot(slot_bytes);
    if (!slot) break;
    slots.emplace_back(std::move(*slot));
  }
  if (slots.empty()) {
    throw std::runtime_error("arena could not allocate one benchmark slot");
  }
  if (!arena.prefault(threads)) {
    throw std::runtime_error("prefault failed");
  }
  const auto measurement = measure(arena, slots, reads);
  std::cout << "mode=" << numa_hugepage::allocation_mode_name(arena.allocation_mode())
            << " capacity_mb=" << (arena.capacity_bytes() / (1024u * 1024u))
            << " slots=" << slots.size() << " GB/s=" << std::fixed << std::setprecision(3)
            << measurement.gb_per_second << " ns/read=" << std::setprecision(2)
            << measurement.ns_per_read << " checksum=" << measurement.checksum << '\n';
  return measurement;
}

}  // namespace

int main(int argc, char** argv) {
  Arguments arguments;
  if (!parse_arguments(argc, argv, &arguments)) {
    return argc > 1 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h") ? 0 : 2;
  }
  try {
    if (arguments.size_mb > std::numeric_limits<std::size_t>::max() / (1024u * 1024u)) {
      throw std::runtime_error("size is too large");
    }
    const std::size_t bytes = arguments.size_mb * 1024u * 1024u;
    if (arguments.slot_kb > std::numeric_limits<std::size_t>::max() / 1024u) {
      throw std::runtime_error("--slot-kb is too large");
    }
    const std::size_t slot_bytes = arguments.slot_kb * 1024u;
    if (slot_bytes < sizeof(std::uint64_t) || slot_bytes % kPage4KiB != 0u) {
      throw std::runtime_error("--slot-kb must describe a positive 4 KiB-aligned slot");
    }
    std::cout << "numa-hugepage-expert-arena benchmark size_mb=" << arguments.size_mb
              << " reads=" << arguments.reads << "\n";
    std::cout << "4 KiB baseline\n";
    const auto standard = run_case(PagePolicy::Force4KiB, bytes, slot_bytes, arguments.reads,
                                   arguments.threads);
    std::cout << "huge-page preference\n";
    const auto preferred = run_case(PagePolicy::TryHugePages, bytes, slot_bytes, arguments.reads,
                                    arguments.threads);
    std::cout << "comparison bandwidth_ratio=" << (preferred.gb_per_second / standard.gb_per_second)
              << " latency_ratio=" << (preferred.ns_per_read / standard.ns_per_read) << '\n';
  } catch (const std::exception& error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
