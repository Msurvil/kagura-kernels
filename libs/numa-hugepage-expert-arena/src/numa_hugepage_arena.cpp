/*
 * Copyright (c) 2026 Cleanroom Contributors
 * SPDX-License-Identifier: MIT
 */
#include "numa_hugepage_arena.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/mempolicy.h>
#if defined(__has_include)
#if __has_include(<linux/mman.h>)
#include <linux/mman.h>
#endif
#endif
#include <sys/syscall.h>
#endif
#endif

namespace numa_hugepage {
namespace detail {

struct Mapping {
  void* base = nullptr;
  std::size_t bytes = 0;
  AllocationMode mode = AllocationMode::Standard4KiB;
  bool numa_binding_succeeded = false;
};

#ifdef _WIN32

[[nodiscard]] bool enable_lock_memory_privilege() noexcept {
  HANDLE token = nullptr;
  if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
    return false;
  }

  LUID luid{};
  TOKEN_PRIVILEGES privileges{};
  const bool looked_up = LookupPrivilegeValueA(nullptr, SE_LOCK_MEMORY_NAME, &luid) != FALSE;
  if (looked_up) {
    privileges.PrivilegeCount = 1;
    privileges.Privileges[0].Luid = luid;
    privileges.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    (void)AdjustTokenPrivileges(token, FALSE, &privileges, sizeof(privileges), nullptr, nullptr);
  }
  const bool enabled = looked_up && GetLastError() == ERROR_SUCCESS;
  CloseHandle(token);
  return enabled;
}

[[nodiscard]] void* windows_virtual_alloc(std::size_t bytes, DWORD flags, int numa_node,
                                          bool* used_numa) noexcept {
  if (numa_node >= 0) {
    void* address = VirtualAllocExNuma(GetCurrentProcess(), nullptr, bytes, flags, PAGE_READWRITE,
                                       static_cast<DWORD>(numa_node));
    if (address != nullptr) {
      *used_numa = true;
      return address;
    }
  }
  *used_numa = false;
  return VirtualAlloc(nullptr, bytes, flags, PAGE_READWRITE);
}

[[nodiscard]] Mapping map_backing(std::size_t bytes, const ArenaOptions& options) {
  Mapping result{};
  const SIZE_T large_page_minimum = GetLargePageMinimum();
  if (options.page_policy == PagePolicy::TryHugePages &&
      large_page_minimum == static_cast<SIZE_T>(kHugePage2MiB) &&
      bytes % kHugePage2MiB == 0 && enable_lock_memory_privilege()) {
    bool used_numa = false;
    result.base = windows_virtual_alloc(bytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                                        options.numa_node, &used_numa);
    if (result.base != nullptr) {
      result.bytes = bytes;
      result.mode = AllocationMode::HugePage2MiB;
      result.numa_binding_succeeded = options.numa_node < 0 || used_numa;
      return result;
    }
  }

  bool used_numa = false;
  result.base = windows_virtual_alloc(bytes, MEM_RESERVE | MEM_COMMIT, options.numa_node, &used_numa);
  if (result.base == nullptr) {
    throw std::bad_alloc();
  }
  result.bytes = bytes;
  result.mode = AllocationMode::Standard4KiB;
  result.numa_binding_succeeded = options.numa_node < 0 || used_numa;
  return result;
}

void unmap_backing(Mapping& mapping) noexcept {
  if (mapping.base != nullptr) {
    (void)VirtualFree(mapping.base, 0, MEM_RELEASE);
    mapping.base = nullptr;
  }
}

#else

#if defined(MAP_HUGE_2MB)
constexpr int kMapHuge2MiB = MAP_HUGE_2MB;
#elif defined(MAP_HUGE_SHIFT)
constexpr int kMapHuge2MiB = (21 << MAP_HUGE_SHIFT);
#else
constexpr int kMapHuge2MiB = 0;
#endif

[[nodiscard]] bool bind_linux_numa(void* address, std::size_t bytes, int node) noexcept {
#if defined(__linux__) && defined(SYS_mbind) && defined(MPOL_BIND)
  if (node < 0) {
    return true;
  }
  constexpr std::size_t bits_per_word = sizeof(unsigned long) * 8u;
  const std::size_t node_index = static_cast<std::size_t>(node);
  const std::size_t words = node_index / bits_per_word + 1u;
  try {
    std::vector<unsigned long> mask(words, 0u);
    mask[node_index / bits_per_word] |= 1ul << (node_index % bits_per_word);
    const long result = syscall(SYS_mbind, address, bytes, MPOL_BIND, mask.data(),
                               static_cast<unsigned long>(words * bits_per_word), 0u);
    return result == 0;
  } catch (...) {
    return false;
  }
#else
  (void)address;
  (void)bytes;
  (void)node;
  return node < 0;
#endif
}

[[nodiscard]] void* map_aligned_2mib(std::size_t bytes, void** mapped_base,
                                     std::size_t* mapped_bytes) noexcept {
  if (bytes > std::numeric_limits<std::size_t>::max() - kHugePage2MiB) {
    return MAP_FAILED;
  }
  const std::size_t request = bytes + kHugePage2MiB;
  void* raw = mmap(nullptr, request, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) {
    return MAP_FAILED;
  }
  const auto raw_address = reinterpret_cast<std::uintptr_t>(raw);
  const auto aligned_address =
      (raw_address + kHugePage2MiB - 1u) & ~(static_cast<std::uintptr_t>(kHugePage2MiB) - 1u);
  const std::size_t prefix = static_cast<std::size_t>(aligned_address - raw_address);
  const std::size_t suffix = request - prefix - bytes;
  if (prefix != 0u) {
    (void)munmap(raw, prefix);
  }
  if (suffix != 0u) {
    (void)munmap(reinterpret_cast<void*>(aligned_address + bytes), suffix);
  }
  *mapped_base = reinterpret_cast<void*>(aligned_address);
  *mapped_bytes = bytes;
  return *mapped_base;
}

[[nodiscard]] Mapping map_backing(std::size_t bytes, const ArenaOptions& options) {
  Mapping result{};
  if (options.page_policy == PagePolicy::TryHugePages && bytes % kHugePage2MiB == 0 &&
      kMapHuge2MiB != 0) {
    const int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | kMapHuge2MiB;
    void* address = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (address != MAP_FAILED) {
      result.base = address;
      result.bytes = bytes;
      result.mode = AllocationMode::HugePage2MiB;
      result.numa_binding_succeeded = bind_linux_numa(address, bytes, options.numa_node);
      if (options.numa_node < 0) {
        result.numa_binding_succeeded = true;
      }
      return result;
    }
  }

  if (options.page_policy == PagePolicy::TryHugePages) {
    void* mapped_base = nullptr;
    std::size_t mapped_bytes = 0;
    void* address = map_aligned_2mib(bytes, &mapped_base, &mapped_bytes);
    if (address != MAP_FAILED) {
#if defined(MADV_HUGEPAGE)
      if (madvise(address, bytes, MADV_HUGEPAGE) == 0) {
        result.base = address;
        result.bytes = bytes;
        result.mode = AllocationMode::TransparentHugePage2MiB;
        result.numa_binding_succeeded = bind_linux_numa(address, bytes, options.numa_node);
        if (options.numa_node < 0) {
          result.numa_binding_succeeded = true;
        }
        return result;
      }
#endif
      (void)munmap(mapped_base, mapped_bytes);
    }
  }

  void* address = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (address == MAP_FAILED) {
    throw std::bad_alloc();
  }
  result.base = address;
  result.bytes = bytes;
  result.mode = AllocationMode::Standard4KiB;
  result.numa_binding_succeeded = bind_linux_numa(address, bytes, options.numa_node);
  if (options.numa_node < 0) {
    result.numa_binding_succeeded = true;
  }
  return result;
}

void unmap_backing(Mapping& mapping) noexcept {
  if (mapping.base != nullptr) {
    (void)munmap(mapping.base, mapping.bytes);
    mapping.base = nullptr;
  }
}

#endif

[[nodiscard]] std::size_t round_up_page(std::size_t bytes) {
  if (bytes == 0u) {
    return 0u;
  }
  if (bytes > std::numeric_limits<std::size_t>::max() - (kPage4KiB - 1u)) {
    throw std::overflow_error("slot size overflow");
  }
  return (bytes + kPage4KiB - 1u) & ~(kPage4KiB - 1u);
}

struct ArenaState {
  explicit ArenaState(std::size_t capacity, const ArenaOptions& options)
      : capacity_bytes(capacity),
        fixed_slot_bytes(round_up_page(options.fixed_slot_bytes)),
        requested_numa_node(options.numa_node) {
    mapping = map_backing(capacity, options);
    base = static_cast<std::byte*>(mapping.base);
    mode = mapping.mode;
    numa_binding_succeeded = mapping.numa_binding_succeeded;
    try {
      if (fixed_slot_bytes == 0u) {
        free_blocks.emplace(0u, capacity);
      } else {
        const std::size_t slot_count = capacity / fixed_slot_bytes;
        fixed_free_offsets.reserve(slot_count);
        for (std::size_t index = slot_count; index != 0u; --index) {
          fixed_free_offsets.push_back((index - 1u) * fixed_slot_bytes);
        }
      }
    } catch (...) {
      unmap_backing(mapping);
      throw;
    }
  }

  ~ArenaState() { unmap_backing(mapping); }

  ArenaState(const ArenaState&) = delete;
  ArenaState& operator=(const ArenaState&) = delete;

  mutable std::mutex mutex;
  Mapping mapping{};
  std::byte* base = nullptr;
  std::size_t capacity_bytes = 0;
  std::size_t fixed_slot_bytes = 0;
  AllocationMode mode = AllocationMode::Standard4KiB;
  int requested_numa_node = -1;
  bool numa_binding_succeeded = false;
  std::size_t used_bytes = 0;
  std::vector<std::size_t> fixed_free_offsets;
  // offset -> length. Blocks are coalesced on release.
  std::map<std::size_t, std::size_t> free_blocks;
};

}  // namespace detail

ExpertSlot::ExpertSlot(std::shared_ptr<detail::ArenaState> state, std::size_t offset,
                       std::size_t size, std::byte* pointer) noexcept
    : state_(std::move(state)), offset_(offset), size_(size), pointer_(pointer) {}

ExpertSlot::ExpertSlot(ExpertSlot&& other) noexcept
    : state_(std::move(other.state_)), offset_(other.offset_), size_(other.size_),
      pointer_(other.pointer_) {
  other.offset_ = 0;
  other.size_ = 0;
  other.pointer_ = nullptr;
}

ExpertSlot& ExpertSlot::operator=(ExpertSlot&& other) noexcept {
  if (this != &other) {
    release();
    state_ = std::move(other.state_);
    offset_ = other.offset_;
    size_ = other.size_;
    pointer_ = other.pointer_;
    other.offset_ = 0;
    other.size_ = 0;
    other.pointer_ = nullptr;
  }
  return *this;
}

ExpertSlot::~ExpertSlot() { release(); }

void* ExpertSlot::data() noexcept { return pointer_; }
const void* ExpertSlot::data() const noexcept { return pointer_; }

std::span<std::byte> ExpertSlot::view(std::size_t offset, std::size_t length) noexcept {
  if (length == static_cast<std::size_t>(-1)) {
    if (offset > size_) {
      return {};
    }
    length = size_ - offset;
  }
  if (offset > size_ || length > size_ - offset) {
    return {};
  }
  return {pointer_ + offset, length};
}

std::span<const std::byte> ExpertSlot::view(std::size_t offset, std::size_t length) const noexcept {
  if (length == static_cast<std::size_t>(-1)) {
    if (offset > size_) {
      return {};
    }
    length = size_ - offset;
  }
  if (offset > size_ || length > size_ - offset) {
    return {};
  }
  return {pointer_ + offset, length};
}

void* ExpertSlot::checked_data(std::size_t offset, std::size_t length) noexcept {
  if (offset > size_ || length > size_ - offset) {
    return nullptr;
  }
  return pointer_ + offset;
}

const void* ExpertSlot::checked_data(std::size_t offset, std::size_t length) const noexcept {
  if (offset > size_ || length > size_ - offset) {
    return nullptr;
  }
  return pointer_ + offset;
}

void ExpertSlot::release() noexcept {
  if (!state_) {
    return;
  }
  auto state = std::move(state_);
  {
    std::lock_guard lock(state->mutex);
    if (size_ != 0u) {
      if (state->fixed_slot_bytes != 0u) {
        state->fixed_free_offsets.push_back(offset_);
      } else {
        auto next = state->free_blocks.lower_bound(offset_);
        std::size_t merged_offset = offset_;
        std::size_t merged_size = size_;
        if (next != state->free_blocks.begin()) {
          auto previous = std::prev(next);
          if (previous->first + previous->second == offset_) {
            merged_offset = previous->first;
            merged_size += previous->second;
            state->free_blocks.erase(previous);
          }
        }
        next = state->free_blocks.lower_bound(offset_);
        if (next != state->free_blocks.end() && offset_ + size_ == next->first) {
          merged_size += next->second;
          state->free_blocks.erase(next);
        }
        state->free_blocks.emplace(merged_offset, merged_size);
      }
      assert(state->used_bytes >= size_);
      state->used_bytes -= size_;
    }
  }
  offset_ = 0;
  size_ = 0;
  pointer_ = nullptr;
}

ExpertArena::ExpertArena(const ArenaOptions& options) {
  std::size_t capacity = options.max_arena_bytes & ~(kPage4KiB - 1u);
  if (capacity == 0u) {
    throw std::invalid_argument("max_arena_bytes must be at least 4 KiB");
  }
  if (options.fixed_slot_bytes != 0u) {
    const std::size_t fixed_size = detail::round_up_page(options.fixed_slot_bytes);
    if (fixed_size == 0u || fixed_size > capacity) {
      throw std::invalid_argument("fixed_slot_bytes must fit inside max_arena_bytes");
    }
    capacity = (capacity / fixed_size) * fixed_size;
  }
  state_ = std::make_shared<detail::ArenaState>(capacity, options);
}

std::optional<ExpertSlot> ExpertArena::allocate_slot(std::size_t bytes) {
  if (!state_ || bytes == 0u) {
    return std::nullopt;
  }
  const std::size_t requested = detail::round_up_page(bytes);
  if (requested > state_->capacity_bytes) {
    return std::nullopt;
  }
  std::lock_guard lock(state_->mutex);
  if (state_->fixed_slot_bytes != 0u) {
    if (requested > state_->fixed_slot_bytes || state_->fixed_free_offsets.empty()) {
      return std::nullopt;
    }
    const std::size_t offset = state_->fixed_free_offsets.back();
    state_->fixed_free_offsets.pop_back();
    state_->used_bytes += state_->fixed_slot_bytes;
    return ExpertSlot(state_, offset, state_->fixed_slot_bytes, state_->base + offset);
  }
  for (auto it = state_->free_blocks.begin(); it != state_->free_blocks.end(); ++it) {
    if (it->second < requested) {
      continue;
    }
    const std::size_t offset = it->first;
    const std::size_t remaining = it->second - requested;
    state_->free_blocks.erase(it);
    if (remaining != 0u) {
      state_->free_blocks.emplace(offset + requested, remaining);
    }
    state_->used_bytes += requested;
    return ExpertSlot(state_, offset, requested, state_->base + offset);
  }
  return std::nullopt;
}

bool ExpertArena::prefault(std::size_t num_threads) const {
  if (!state_ || state_->base == nullptr || state_->capacity_bytes == 0u) {
    return false;
  }
  if (num_threads == 0u) {
    num_threads = std::max<std::size_t>(1u, std::thread::hardware_concurrency());
  }
  const std::size_t page_count = state_->capacity_bytes / kPage4KiB;
  num_threads = std::min(num_threads, page_count);
  std::atomic<std::size_t> next_page{0u};
  auto touch = [&]() {
    volatile std::byte* bytes = state_->base;
    for (;;) {
      const std::size_t page = next_page.fetch_add(1u, std::memory_order_relaxed);
      if (page >= page_count) {
        break;
      }
      bytes[page * kPage4KiB] = static_cast<std::byte>(page & 0xffu);
    }
  };
  std::vector<std::thread> workers;
  workers.reserve(num_threads);
  try {
    for (std::size_t index = 0; index < num_threads; ++index) {
      workers.emplace_back(touch);
    }
  } catch (...) {
    for (auto& worker : workers) {
      if (worker.joinable()) {
        worker.join();
      }
    }
    throw;
  }
  for (auto& worker : workers) {
    worker.join();
  }
  return true;
}

std::size_t ExpertArena::capacity_bytes() const noexcept {
  return state_ ? state_->capacity_bytes : 0u;
}

std::size_t ExpertArena::used_bytes() const noexcept {
  if (!state_) {
    return 0u;
  }
  std::lock_guard lock(state_->mutex);
  return state_->used_bytes;
}

std::size_t ExpertArena::free_bytes() const noexcept {
  if (!state_) {
    return 0u;
  }
  std::lock_guard lock(state_->mutex);
  return state_->capacity_bytes - state_->used_bytes;
}

AllocationMode ExpertArena::allocation_mode() const noexcept {
  return state_ ? state_->mode : AllocationMode::Standard4KiB;
}

int ExpertArena::requested_numa_node() const noexcept {
  return state_ ? state_->requested_numa_node : -1;
}

bool ExpertArena::numa_binding_succeeded() const noexcept {
  return state_ ? state_->numa_binding_succeeded : false;
}

void* ExpertArena::base_address() const noexcept { return state_ ? state_->base : nullptr; }

}  // namespace numa_hugepage
