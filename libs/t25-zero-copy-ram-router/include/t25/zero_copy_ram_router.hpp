#pragma once

// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace t25 {

enum class Tier : std::uint8_t {
  None = 0,
  Pinned = 1,
  Pageable = 2,
  Tier1 = Pinned,
  Tier25 = Pageable,
  TIER1 = Pinned,
  TIER25 = Pageable,
  TIER_1 = Pinned,
  TIER_2_5 = Pageable,
  T25 = Pageable,
  T2_5 = Pageable,
  Tier2_5 = Pageable,
  LockedRam = Pageable,
  PageableRam = Pageable,
  Ram = Pageable
};

enum class ErrorCode : std::uint8_t {
  Ok = 0,
  NotFound,
  InvalidArgument,
  AlreadyResident,
  NoFreeSlot,
  AllSlotsPinned,
  InvalidSlot,
  CopyFailed
};

struct RouterConfig {
  std::uint32_t layers = 1;
  std::uint32_t experts_per_layer = 1;
  std::size_t slot_bytes = 0;
  std::uint32_t t1_slots = 0;
  std::uint32_t t25_slots = 0;
  void* t1_memory = nullptr;
  std::size_t t1_memory_bytes = 0;
  void* t25_memory = nullptr;
  std::size_t t25_memory_bytes = 0;
};

class Router;

// Owning or caller-backed aligned arenas. The Router constructor taking these
// objects borrows their storage, so the pool objects must outlive the Router.
class PoolArena {
 public:
  PoolArena(Tier tier, std::uint32_t slots, std::size_t slot_bytes, void* caller_memory = nullptr,
            std::size_t caller_bytes = 0)
      : tier_(tier), slots_(slots), slot_bytes_(slot_bytes) {
    if (slots_ == 0 || slot_bytes_ == 0 ||
        slot_bytes_ > std::numeric_limits<std::size_t>::max() / slots_) {
      throw std::invalid_argument("pool dimensions must be non-empty and fit size_t");
    }
    bytes_ = static_cast<std::size_t>(slots_) * slot_bytes_;
    if (caller_memory != nullptr) {
      if (caller_bytes < bytes_) throw std::invalid_argument("caller arena is too small");
      data_ = static_cast<std::byte*>(caller_memory);
    } else {
      data_ = static_cast<std::byte*>(::operator new(bytes_, std::align_val_t(64)));
      owned_ = std::unique_ptr<std::byte, void (*)(std::byte*)>(
          data_, [](std::byte* ptr) { ::operator delete(ptr, std::align_val_t(64)); });
    }
  }
  PoolArena(const PoolArena&) = delete;
  PoolArena& operator=(const PoolArena&) = delete;
  PoolArena(PoolArena&&) = delete;
  PoolArena& operator=(PoolArena&&) = delete;
  ~PoolArena() = default;

  [[nodiscard]] Tier tier() const noexcept { return tier_; }
  [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
  [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] std::byte* base() const noexcept { return data_; }
  [[nodiscard]] std::byte* slot_data(std::uint32_t local_slot) const noexcept {
    return local_slot < slots_ ? data_ + static_cast<std::size_t>(local_slot) * slot_bytes_ : nullptr;
  }

 private:
  Tier tier_;
  std::uint32_t slots_;
  std::size_t slot_bytes_;
  std::size_t bytes_ = 0;
  std::byte* data_ = nullptr;
  std::unique_ptr<std::byte, void (*)(std::byte*)> owned_{nullptr, nullptr};
};

class PinnedPool final : public PoolArena {
 public:
  PinnedPool(std::uint32_t slots, std::size_t slot_bytes, void* caller_memory = nullptr,
             std::size_t caller_bytes = 0)
      : PoolArena(Tier::Pinned, slots, slot_bytes, caller_memory, caller_bytes) {}
};

class RamPool final : public PoolArena {
 public:
  RamPool(std::uint32_t slots, std::size_t slot_bytes, void* caller_memory = nullptr,
          std::size_t caller_bytes = 0)
      : PoolArena(Tier::Pageable, slots, slot_bytes, caller_memory, caller_bytes) {}
};

struct ExpertLease {
  // These four fields are intentionally public. They are the complete
  // zero-copy dispatch record passed to a compute or DMA worker.
  const std::byte* data = nullptr;
  Tier tier = Tier::None;
  std::uint32_t slot_id = std::numeric_limits<std::uint32_t>::max();
  std::uint64_t generation = 0;

  ErrorCode code = ErrorCode::NotFound;

  ExpertLease() = default;
  ExpertLease(const ExpertLease&) = delete;
  ExpertLease& operator=(const ExpertLease&) = delete;
  ExpertLease(ExpertLease&& other) noexcept { move_from(std::move(other)); }
  ExpertLease& operator=(ExpertLease&& other) noexcept {
    if (this != &other) {
      reset();
      move_from(std::move(other));
    }
    return *this;
  }
  ~ExpertLease() { reset(); }

  [[nodiscard]] bool ok() const noexcept { return data != nullptr && code == ErrorCode::Ok; }
  [[nodiscard]] operator bool() const noexcept { return ok(); }
  [[nodiscard]] ErrorCode error() const noexcept { return code; }
  void reset() noexcept;

 private:
  friend class Router;
  Router* router_ = nullptr;
  void* slot_ = nullptr;
  void move_from(ExpertLease&& other) noexcept {
    data = other.data;
    tier = other.tier;
    slot_id = other.slot_id;
    generation = other.generation;
    code = other.code;
    router_ = other.router_;
    slot_ = other.slot_;
    other.data = nullptr;
    other.tier = Tier::None;
    other.slot_id = std::numeric_limits<std::uint32_t>::max();
    other.generation = 0;
    other.code = ErrorCode::NotFound;
    other.router_ = nullptr;
    other.slot_ = nullptr;
  }
};

struct Status {
  ErrorCode code = ErrorCode::Ok;
  [[nodiscard]] bool ok() const noexcept { return code == ErrorCode::Ok; }
  [[nodiscard]] operator bool() const noexcept { return ok(); }
  [[nodiscard]] ErrorCode error() const noexcept { return code; }
};

class Router {
 public:
  static constexpr std::uint32_t invalid_slot = std::numeric_limits<std::uint32_t>::max();
  static_assert(std::atomic<std::uint64_t>::is_always_lock_free,
                "t25-router requires lock-free 64-bit atomics");

  explicit Router(const RouterConfig& config)
      : layers_(config.layers), experts_per_layer_(config.experts_per_layer),
        slot_bytes_(config.slot_bytes), total_experts_(checked_expert_count(config)),
        t1_(Tier::Pinned, config.t1_slots, config.slot_bytes, config.t1_memory,
            config.t1_memory_bytes),
        t25_(Tier::Pageable, config.t25_slots, config.slot_bytes, config.t25_memory,
             config.t25_memory_bytes),
        slots_(static_cast<std::size_t>(config.t1_slots) + config.t25_slots),
        entries_(total_experts_), occupancy_words_((slots_.size() + 63U) / 64U),
        occupancy_(occupancy_words_ ? std::make_unique<std::atomic<std::uint64_t>[]>(occupancy_words_)
                                    : nullptr) {
    if (layers_ == 0 || experts_per_layer_ == 0 || slot_bytes_ == 0 || slots_.empty()) {
      throw std::invalid_argument("RouterConfig must describe non-empty pools");
    }
    if (t1_.count != 0 && t25_.count != 0 && t1_.data == t25_.data) {
      throw std::invalid_argument("Tier-1 and Tier-2.5 arenas must be distinct");
    }
    for (std::size_t i = 0; i < occupancy_words_; ++i) {
      occupancy_[i].store(0, std::memory_order_relaxed);
    }
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      slots_[i].id = static_cast<std::uint32_t>(i);
      if (i < t1_.count) {
        slots_[i].tier = Tier::Pinned;
        slots_[i].data = t1_.data + i * slot_bytes_;
      } else {
        slots_[i].tier = Tier::Pageable;
        slots_[i].data = t25_.data + (i - t1_.count) * slot_bytes_;
      }
      slots_[i].generation.store(1, std::memory_order_relaxed);
      slots_[i].state.store(0, std::memory_order_relaxed);
      slots_[i].last_used.store(0, std::memory_order_relaxed);
    }
  }

  Router(std::uint32_t layers, std::uint32_t experts_per_layer, std::size_t slot_bytes,
         std::uint32_t t1_slots, std::uint32_t t25_slots)
      : Router(RouterConfig{layers, experts_per_layer, slot_bytes, t1_slots, t25_slots}) {}

  Router(void* t1_memory, std::size_t t1_memory_bytes, void* t25_memory,
         std::size_t t25_memory_bytes, std::uint32_t layers, std::uint32_t experts_per_layer,
         std::size_t slot_bytes, std::uint32_t t1_slots, std::uint32_t t25_slots)
      : Router(RouterConfig{layers, experts_per_layer, slot_bytes, t1_slots, t25_slots,
                            t1_memory, t1_memory_bytes, t25_memory, t25_memory_bytes}) {}

  Router(const PinnedPool& pinned, const RamPool& ram, std::uint32_t layers,
         std::uint32_t experts_per_layer)
      : Router(RouterConfig{layers,
                            experts_per_layer,
                            checked_pool_slot_bytes(pinned, ram),
                            pinned.slots(),
                            ram.slots(),
                            pinned.base(),
                            pinned.bytes(),
                            ram.base(),
                            ram.bytes()}) {}

  Router(const Router&) = delete;
  Router& operator=(const Router&) = delete;
  ~Router() = default;

  [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }
  [[nodiscard]] std::uint32_t experts_per_layer() const noexcept { return experts_per_layer_; }
  [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }
  [[nodiscard]] std::uint32_t slot_count(Tier tier) const noexcept {
    return tier == Tier::Pinned ? t1_.count : tier == Tier::Pageable ? t25_.count : 0;
  }
  [[nodiscard]] std::size_t occupancy_word_count() const noexcept { return occupancy_words_; }
  [[nodiscard]] std::uint64_t occupancy_word(std::size_t word) const noexcept {
    return word < occupancy_words_ ? occupancy_[word].load(std::memory_order_acquire) : 0;
  }
  [[nodiscard]] const std::byte* pool_base(Tier tier) const noexcept {
    return tier == Tier::Pinned ? t1_.data : tier == Tier::Pageable ? t25_.data : nullptr;
  }
  [[nodiscard]] const std::byte* pool_slot_data(Tier tier, std::uint32_t local_slot) const noexcept {
    if (tier == Tier::Pinned && local_slot < t1_.count) return t1_.data + local_slot * slot_bytes_;
    if (tier == Tier::Pageable && local_slot < t25_.count) {
      return t25_.data + local_slot * slot_bytes_;
    }
    return nullptr;
  }
  [[nodiscard]] const std::byte* slot_data(std::uint32_t slot_id) const noexcept {
    return slot_id < slots_.size() ? slots_[slot_id].data : nullptr;
  }
  [[nodiscard]] std::byte* writable_slot_data(std::uint32_t slot_id) noexcept {
    return slot_id < slots_.size() ? slots_[slot_id].data : nullptr;
  }
  [[nodiscard]] bool slot_occupied(std::uint32_t slot_id) const noexcept {
    if (slot_id >= slots_.size()) return false;
    return (occupancy_[slot_id / 64U].load(std::memory_order_acquire) &
            (1ULL << (slot_id % 64U))) != 0;
  }
  [[nodiscard]] Tier preferred_tier(std::uint32_t layer, std::uint32_t expert) const noexcept {
    const std::size_t key = key_for(layer, expert);
    if (key == invalid_key) return Tier::None;
    std::lock_guard<std::mutex> lock(manager_mutex_);
    const Slot* slot = entries_[key].slot.load(std::memory_order_acquire);
    return slot == nullptr ? Tier::None : slot->preferred;
  }

  // A hot hit consists only of atomic loads, a bounded compare-exchange, and
  // an atomic LRU touch. It does not take the management mutex or allocate.
  [[nodiscard]] ExpertLease lookup(std::uint32_t layer, std::uint32_t expert) noexcept {
    ExpertLease result;
    const std::size_t key = key_for(layer, expert);
    if (key == invalid_key) {
      result.code = ErrorCode::InvalidArgument;
      return result;
    }
    for (unsigned attempt = 0; attempt != 8; ++attempt) {
      Slot* slot = entries_[key].slot.load(std::memory_order_acquire);
      if (slot == nullptr) {
        result.code = ErrorCode::NotFound;
        return result;
      }
      const std::uint64_t generation = slot->generation.load(std::memory_order_acquire);
      if (!try_acquire(*slot)) {
        continue;
      }
      // A writer can only publish a new descriptor after setting the writer
      // bit, so this validation closes the descriptor/state race as well as
      // protecting against a stale generation observation.
      if (entries_[key].slot.load(std::memory_order_acquire) != slot ||
          slot->generation.load(std::memory_order_acquire) != generation ||
          (slot->state.load(std::memory_order_acquire) & kWritingMask) != 0) {
        release_reader(*slot);
        continue;
      }
      touch(*slot);
      result.data = slot->data;
      result.tier = slot->tier;
      result.slot_id = slot->id;
      result.generation = generation;
      result.code = ErrorCode::Ok;
      result.router_ = this;
      result.slot_ = slot;
      return result;
    }
    result.code = ErrorCode::NotFound;
    return result;
  }

  [[nodiscard]] ExpertLease acquire(std::uint32_t layer, std::uint32_t expert) noexcept {
    return lookup(layer, expert);
  }

  // Installs an already initialized slot without copying any bytes. This is
  // useful when a DMA producer or caller-owned arena has filled the slot.
  [[nodiscard]] Status install(std::uint32_t layer, std::uint32_t expert, Tier tier,
                               std::uint32_t slot_id = invalid_slot) {
    const std::size_t key = key_for(layer, expert);
    if (key == invalid_key || (tier != Tier::Pinned && tier != Tier::Pageable)) {
      return {ErrorCode::InvalidArgument};
    }
    std::lock_guard<std::mutex> lock(manager_mutex_);
    if (entries_[key].slot.load(std::memory_order_relaxed) != nullptr) {
      return {ErrorCode::AlreadyResident};
    }
    Slot* slot = reserve_slot_locked(tier, slot_id);
    if (slot == nullptr) {
      return {ErrorCode::AllSlotsPinned};
    }
    slot->layer = layer;
    slot->expert = expert;
    slot->preferred = tier;
    touch(*slot);
    entries_[key].slot.store(slot, std::memory_order_release);
    finish_write(*slot);
    return {ErrorCode::Ok};
  }

  // The only copy in the library is this explicit initial population API.
  // Promotion, demotion, lookup, and eviction never copy slot contents.
  [[nodiscard]] Status load(std::uint32_t layer, std::uint32_t expert, Tier tier,
                            const void* source, std::size_t source_bytes) {
    const std::size_t key = key_for(layer, expert);
    if (key == invalid_key || source == nullptr || source_bytes != slot_bytes_ ||
        (tier != Tier::Pinned && tier != Tier::Pageable)) {
      return {ErrorCode::InvalidArgument};
    }
    Slot* slot = nullptr;
    {
      std::lock_guard<std::mutex> lock(manager_mutex_);
      if (entries_[key].slot.load(std::memory_order_relaxed) != nullptr) {
        return {ErrorCode::AlreadyResident};
      }
      slot = reserve_slot_locked(tier, invalid_slot);
      if (slot == nullptr) {
        return {ErrorCode::AllSlotsPinned};
      }
      slot->layer = layer;
      slot->expert = expert;
      slot->preferred = tier;
    }
    try {
      std::memcpy(slot->data, source, slot_bytes_);
      bytes_copied_.fetch_add(slot_bytes_, std::memory_order_relaxed);
      copy_operations_.fetch_add(1, std::memory_order_relaxed);
    } catch (...) {
      std::lock_guard<std::mutex> lock(manager_mutex_);
      clear_reserved_slot_locked(*slot);
      return {ErrorCode::CopyFailed};
    }
    {
      std::lock_guard<std::mutex> lock(manager_mutex_);
      touch(*slot);
      entries_[key].slot.store(slot, std::memory_order_release);
      finish_write(*slot);
    }
    return {ErrorCode::Ok};
  }

  [[nodiscard]] Status load_copy(std::uint32_t layer, std::uint32_t expert, Tier tier,
                                 const void* source, std::size_t source_bytes) {
    return load(layer, expert, tier, source, source_bytes);
  }

  [[nodiscard]] Status load(std::uint32_t layer, std::uint32_t expert, Tier tier,
                            const std::byte* source) {
    return load(layer, expert, tier, source, slot_bytes_);
  }
  [[nodiscard]] Status load(std::uint32_t layer, std::uint32_t expert,
                            const std::byte* source, Tier tier) {
    return load(layer, expert, tier, source, slot_bytes_);
  }

  // Logical tier changes adjust eviction preference only. The resident bytes
  // remain in their physical arena, so this operation is zero-copy.
  [[nodiscard]] Status promote(std::uint32_t layer, std::uint32_t expert) noexcept {
    return set_preference(layer, expert, Tier::Pinned);
  }
  [[nodiscard]] Status promote(std::uint32_t layer, std::uint32_t expert, Tier preferred) noexcept {
    return set_preference(layer, expert, preferred);
  }
  [[nodiscard]] Status demote(std::uint32_t layer, std::uint32_t expert) noexcept {
    return set_preference(layer, expert, Tier::Pageable);
  }
  [[nodiscard]] Status demote(std::uint32_t layer, std::uint32_t expert, Tier preferred) noexcept {
    return set_preference(layer, expert, preferred);
  }
  [[nodiscard]] Status set_preference(std::uint32_t layer, std::uint32_t expert,
                                      Tier preferred) noexcept {
    const std::size_t key = key_for(layer, expert);
    if (key == invalid_key || (preferred != Tier::Pinned && preferred != Tier::Pageable)) {
      return {ErrorCode::InvalidArgument};
    }
    std::lock_guard<std::mutex> lock(manager_mutex_);
    Slot* slot = entries_[key].slot.load(std::memory_order_acquire);
    if (slot == nullptr) return {ErrorCode::NotFound};
    slot->preferred = preferred;
    touch(*slot);
    return {ErrorCode::Ok};
  }

  // Reclaims one least-recently-used, unleased slot in the requested pool.
  // A generation increment makes every old dispatch record stale.
  [[nodiscard]] Status evict_one(Tier tier) noexcept {
    std::lock_guard<std::mutex> lock(manager_mutex_);
    Slot* candidate = choose_candidate_locked(tier);
    if (candidate == nullptr || !reclaim_locked(*candidate)) {
      return {ErrorCode::AllSlotsPinned};
    }
    return {ErrorCode::Ok};
  }

  [[nodiscard]] std::size_t bytes_copied() const noexcept {
    return bytes_copied_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t copy_operations() const noexcept {
    return copy_operations_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint32_t active_leases() const noexcept {
    std::uint64_t total = 0;
    for (const Slot& slot : slots_) total += reader_count(slot);
    return total > std::numeric_limits<std::uint32_t>::max()
               ? std::numeric_limits<std::uint32_t>::max()
               : static_cast<std::uint32_t>(total);
  }

  struct Invariants {
    bool slot_conservation = false;
    bool unique_residency = false;
    bool zero_leaked_leases = false;
    std::uint32_t free_slots = 0;
    std::uint32_t t1_resident = 0;
    std::uint32_t t25_resident = 0;
    std::uint32_t leaked_leases = 0;
    [[nodiscard]] bool ok() const noexcept {
      return slot_conservation && unique_residency && zero_leaked_leases;
    }
    [[nodiscard]] operator bool() const noexcept { return ok(); }
  };

  [[nodiscard]] Invariants verify_invariants() const {
    std::lock_guard<std::mutex> lock(manager_mutex_);
    Invariants out;
    out.unique_residency = true;
    std::vector<std::uint8_t> seen(total_experts_, 0);
    for (const Slot& slot : slots_) {
      const std::uint64_t state = slot.state.load(std::memory_order_acquire);
      const std::uint32_t count = static_cast<std::uint32_t>(state & kCountMask);
      out.leaked_leases += count;
      if (slot.layer == invalid_dimension) {
        ++out.free_slots;
      } else {
        if (slot.tier == Tier::Pinned) ++out.t1_resident;
        if (slot.tier == Tier::Pageable) ++out.t25_resident;
        const std::size_t key = key_for(slot.layer, slot.expert);
        if (key >= seen.size() || seen[key] != 0 ||
            entries_[key].slot.load(std::memory_order_acquire) != &slot) {
          out.unique_residency = false;
        } else {
          seen[key] = 1;
        }
      }
    }
    if (out.t1_resident + out.t25_resident + out.free_slots == slots_.size()) {
      out.slot_conservation = true;
    }
    out.zero_leaked_leases = out.leaked_leases == 0;
    return out;
  }

 private:
  static constexpr std::uint64_t kWritingMask = 1ULL << 63U;
  static constexpr std::uint64_t kCountMask = ~kWritingMask;
  static constexpr std::uint32_t invalid_dimension = std::numeric_limits<std::uint32_t>::max();
  static constexpr std::size_t invalid_key = std::numeric_limits<std::size_t>::max();

  struct Pool {
    Tier tier;
    std::uint32_t count;
    std::size_t bytes;
    std::byte* data = nullptr;
    std::unique_ptr<std::byte, void (*)(std::byte*)> owned{nullptr, nullptr};

    Pool(Tier pool_tier, std::uint32_t pool_count, std::size_t slot_size, void* caller_memory,
         std::size_t caller_bytes)
        : tier(pool_tier), count(pool_count), bytes(0) {
      if (pool_count == 0) return;
      if (slot_size > std::numeric_limits<std::size_t>::max() / pool_count) {
        throw std::invalid_argument("pool size overflows size_t");
      }
      bytes = static_cast<std::size_t>(pool_count) * slot_size;
      if (caller_memory != nullptr) {
        if (caller_bytes < bytes) throw std::invalid_argument("caller arena is too small");
        data = static_cast<std::byte*>(caller_memory);
      } else {
        data = static_cast<std::byte*>(::operator new(bytes, std::align_val_t(64)));
        owned = std::unique_ptr<std::byte, void (*)(std::byte*)>(
            data, [](std::byte* ptr) { ::operator delete(ptr, std::align_val_t(64)); });
      }
    }
  };

  struct Slot {
    std::uint32_t id = invalid_slot;
    Tier tier = Tier::None;
    Tier preferred = Tier::None;
    std::byte* data = nullptr;
    std::uint32_t layer = invalid_dimension;
    std::uint32_t expert = invalid_dimension;
    std::atomic<std::uint64_t> generation{1};
    // Low 63 bits are the reader count. Bit 63 is the writer/reclaim bit.
    std::atomic<std::uint64_t> state{0};
    std::atomic<std::uint64_t> last_used{0};
  };

  struct Entry {
    std::atomic<Slot*> slot{nullptr};
  };

  static std::uint32_t checked_expert_count(const RouterConfig& config) {
    if (config.layers == 0 || config.experts_per_layer == 0 ||
        static_cast<std::uint64_t>(config.layers) * config.experts_per_layer >
            std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("invalid layer/expert dimensions");
    }
    return static_cast<std::uint32_t>(config.layers) * config.experts_per_layer;
  }

  static std::size_t checked_pool_slot_bytes(const PinnedPool& pinned,
                                             const RamPool& ram) {
    if (pinned.slot_bytes() != ram.slot_bytes()) {
      throw std::invalid_argument("pool slot sizes must match");
    }
    return pinned.slot_bytes();
  }

  std::size_t key_for(std::uint32_t layer, std::uint32_t expert) const noexcept {
    if (layer >= layers_ || expert >= experts_per_layer_) return invalid_key;
    return static_cast<std::size_t>(layer) * experts_per_layer_ + expert;
  }

  static std::uint32_t reader_count(const Slot& slot) noexcept {
    return static_cast<std::uint32_t>(slot.state.load(std::memory_order_acquire) & kCountMask);
  }

  bool try_acquire(Slot& slot) noexcept {
    std::uint64_t state = slot.state.load(std::memory_order_acquire);
    for (;;) {
      if ((state & kWritingMask) != 0 || (state & kCountMask) == kCountMask) return false;
      const std::uint64_t desired = state + 1;
      if (slot.state.compare_exchange_weak(state, desired, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
        if ((state & kCountMask) == 0) {
          occupancy_[slot.id / 64U].fetch_or(1ULL << (slot.id % 64U), std::memory_order_release);
        }
        return true;
      }
    }
  }

  void release_reader(Slot& slot) noexcept {
    std::uint64_t state = slot.state.load(std::memory_order_acquire);
    for (;;) {
      const std::uint64_t count = state & kCountMask;
      if (count == 0) return;
      // The final reader briefly owns the writer bit while clearing the
      // occupancy word. This orders the two atomics so a reclaim cannot race
      // a delayed bit clear and leave a newly acquired reader unmarked.
      const std::uint64_t desired = count == 1 ? kWritingMask : state - 1;
      if (slot.state.compare_exchange_weak(state, desired, std::memory_order_release,
                                           std::memory_order_relaxed)) {
        if (count == 1) {
          occupancy_[slot.id / 64U].fetch_and(~(1ULL << (slot.id % 64U)),
                                              std::memory_order_release);
          slot.state.store(0, std::memory_order_release);
        }
        return;
      }
    }
  }

  bool begin_write(Slot& slot) noexcept {
    std::uint64_t expected = 0;
    return slot.state.compare_exchange_strong(expected, kWritingMask, std::memory_order_acquire,
                                              std::memory_order_relaxed);
  }

  void finish_write(Slot& slot) noexcept { slot.state.store(0, std::memory_order_release); }

  Slot* reserve_slot_locked(Tier tier, std::uint32_t requested) noexcept {
    if (requested != invalid_slot) {
      if (requested >= slots_.size() || slots_[requested].tier != tier) return nullptr;
      Slot& slot = slots_[requested];
      if (slot.layer != invalid_dimension || !begin_write(slot)) return nullptr;
      slot.generation.fetch_add(1, std::memory_order_acq_rel);
      return &slot;
    }
    for (Slot& slot : slots_) {
      if (slot.tier == tier && slot.layer == invalid_dimension && begin_write(slot)) return &slot;
    }
    Slot* candidate = choose_candidate_locked(tier);
    if (candidate == nullptr || !begin_write(*candidate)) return nullptr;
    detach_slot_locked(*candidate);
    return candidate;
  }

  Slot* choose_candidate_locked(Tier tier) noexcept {
    Slot* candidate = nullptr;
    std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
    for (Slot& slot : slots_) {
      if (slot.tier != tier || slot.layer == invalid_dimension) continue;
      if (slot.state.load(std::memory_order_acquire) != 0) continue;
      const std::uint64_t used = slot.last_used.load(std::memory_order_relaxed);
      const bool candidate_protected = candidate != nullptr && candidate->preferred == tier;
      const bool slot_protected = slot.preferred == tier;
      if (candidate == nullptr || (!slot_protected && candidate_protected) ||
          (slot_protected == candidate_protected && used < oldest)) {
        candidate = &slot;
        oldest = used;
      }
    }
    return candidate;
  }

  bool reclaim_locked(Slot& slot) noexcept {
    if (!begin_write(slot)) return false;
    detach_slot_locked(slot);
    finish_write(slot);
    return true;
  }

  // The caller owns the writer bit while this function runs. Keeping that bit
  // set allows a loader to fill a freshly reclaimed slot without a race with
  // a hot lookup between detach and publication.
  void detach_slot_locked(Slot& slot) noexcept {
    const std::size_t key = key_for(slot.layer, slot.expert);
    if (key != invalid_key) entries_[key].slot.store(nullptr, std::memory_order_release);
    slot.layer = invalid_dimension;
    slot.expert = invalid_dimension;
    slot.preferred = Tier::None;
    slot.generation.fetch_add(1, std::memory_order_acq_rel);
  }

  void clear_reserved_slot_locked(Slot& slot) noexcept {
    slot.layer = invalid_dimension;
    slot.expert = invalid_dimension;
    slot.preferred = Tier::None;
    finish_write(slot);
  }

  void touch(Slot& slot) noexcept {
    const std::uint64_t stamp = clock_.fetch_add(1, std::memory_order_relaxed) + 1;
    std::uint64_t old = slot.last_used.load(std::memory_order_relaxed);
    while (old < stamp &&
           !slot.last_used.compare_exchange_weak(old, stamp, std::memory_order_relaxed,
                                                 std::memory_order_relaxed)) {
    }
  }

  void release_lease(Slot& slot) noexcept { release_reader(slot); }
  friend struct ExpertLease;

  const std::uint32_t layers_;
  const std::uint32_t experts_per_layer_;
  const std::size_t slot_bytes_;
  const std::uint32_t total_experts_;
  Pool t1_;
  Pool t25_;
  std::vector<Slot> slots_;
  std::vector<Entry> entries_;
  const std::size_t occupancy_words_;
  std::unique_ptr<std::atomic<std::uint64_t>[]> occupancy_;
  mutable std::mutex manager_mutex_;
  std::atomic<std::uint64_t> clock_{0};
  std::atomic<std::size_t> bytes_copied_{0};
  std::atomic<std::uint64_t> copy_operations_{0};
};

inline void ExpertLease::reset() noexcept {
  if (router_ != nullptr && slot_ != nullptr) {
    router_->release_lease(*static_cast<Router::Slot*>(slot_));
  }
  data = nullptr;
  tier = Tier::None;
  slot_id = Router::invalid_slot;
  generation = 0;
  code = ErrorCode::NotFound;
  router_ = nullptr;
  slot_ = nullptr;
}

using T25Router = Router;
using ZeroCopyRamRouter = Router;

}  // namespace t25
