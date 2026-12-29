/*
 * Copyright (c) 2026 Cleanroom Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

namespace numa_hugepage {

inline constexpr std::size_t kPage4KiB = 4u * 1024u;
inline constexpr std::size_t kHugePage2MiB = 2u * 1024u * 1024u;

enum class AllocationMode {
  HugePage2MiB,
  TransparentHugePage2MiB,
  Standard4KiB,
};

[[nodiscard]] constexpr std::string_view allocation_mode_name(AllocationMode mode) noexcept {
  switch (mode) {
    case AllocationMode::HugePage2MiB:
      return "2 MiB huge pages";
    case AllocationMode::TransparentHugePage2MiB:
      return "2 MiB transparent huge pages";
    case AllocationMode::Standard4KiB:
      return "4 KiB pages";
  }
  return "unknown";
}

enum class PagePolicy {
  TryHugePages,
  Force4KiB,
};

struct ArenaOptions {
  // The usable capacity is rounded down to a 4 KiB boundary. Values below one
  // page are rejected, so the backing allocation never exceeds this ceiling.
  std::size_t max_arena_bytes = 512u * 1024u * 1024u;
  PagePolicy page_policy = PagePolicy::TryHugePages;
  // -1 leaves placement to the operating system. A non-negative value requests
  // first-touch placement on that NUMA node where the platform supports it.
  int numa_node = -1;
  // Optional O(1) fixed-size mode. Zero keeps the variable-size allocator.
  // Requests up to this 4 KiB-rounded size receive one fixed-size slot.
  std::size_t fixed_slot_bytes = 0;
};

namespace detail {
struct ArenaState;
}

class ExpertSlot final {
 public:
  ExpertSlot() noexcept = default;
  ExpertSlot(const ExpertSlot&) = delete;
  ExpertSlot& operator=(const ExpertSlot&) = delete;
  ExpertSlot(ExpertSlot&& other) noexcept;
  ExpertSlot& operator=(ExpertSlot&& other) noexcept;
  ~ExpertSlot();

  [[nodiscard]] void* data() noexcept;
  [[nodiscard]] const void* data() const noexcept;
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool valid() const noexcept { return state_ != nullptr; }

  // Returns a byte range only when the complete requested range is in-bounds.
  // A zero-length range at size() is valid. Any other invalid range returns an
  // empty span with a null data pointer.
  [[nodiscard]] std::span<std::byte> view(std::size_t offset = 0,
                                          std::size_t length = static_cast<std::size_t>(-1)) noexcept;
  [[nodiscard]] std::span<const std::byte> view(
      std::size_t offset = 0,
      std::size_t length = static_cast<std::size_t>(-1)) const noexcept;

  // Returns nullptr unless [offset, offset + length) is inside this slot.
  [[nodiscard]] void* checked_data(std::size_t offset, std::size_t length = 1) noexcept;
  [[nodiscard]] const void* checked_data(std::size_t offset, std::size_t length = 1) const noexcept;

  // Explicitly returns the slot to the arena. It is safe to call repeatedly.
  void release() noexcept;

 private:
  friend class ExpertArena;
  ExpertSlot(std::shared_ptr<detail::ArenaState> state, std::size_t offset,
             std::size_t size, std::byte* pointer) noexcept;

  std::shared_ptr<detail::ArenaState> state_;
  std::size_t offset_ = 0;
  std::size_t size_ = 0;
  std::byte* pointer_ = nullptr;
};

class ExpertArena final {
 public:
  explicit ExpertArena(const ArenaOptions& options = {});
  ExpertArena(const ExpertArena&) = delete;
  ExpertArena& operator=(const ExpertArena&) = delete;
  ExpertArena(ExpertArena&&) noexcept = default;
  ExpertArena& operator=(ExpertArena&&) noexcept = default;
  ~ExpertArena() = default;

  [[nodiscard]] std::optional<ExpertSlot> allocate_slot(std::size_t bytes);

  // Touches one byte per 4 KiB page. A zero thread count selects a sensible
  // hardware-concurrency based count. Returns false only when the arena has no
  // backing allocation.
  [[nodiscard]] bool prefault(std::size_t num_threads = 0) const;

  [[nodiscard]] std::size_t capacity_bytes() const noexcept;
  [[nodiscard]] std::size_t used_bytes() const noexcept;
  [[nodiscard]] std::size_t free_bytes() const noexcept;
  [[nodiscard]] AllocationMode allocation_mode() const noexcept;
  [[nodiscard]] int requested_numa_node() const noexcept;
  [[nodiscard]] bool numa_binding_succeeded() const noexcept;
  [[nodiscard]] void* base_address() const noexcept;

 private:
  std::shared_ptr<detail::ArenaState> state_;
};

}  // namespace numa_hugepage
