#include "tier_cache/tier_cache.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <unordered_map>
#include <utility>

namespace tier_cache {
namespace {

using Index = std::uint32_t;
constexpr Index kInvalid = std::numeric_limits<Index>::max();

std::uint64_t mix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}

struct Slot {
  std::uint64_t key = 0;
  std::size_t bytes = 0;
  Index hash_next = kInvalid;
  Index prev = kInvalid;
  Index next = kInvalid;
  std::uint8_t state = 0;
  std::uint8_t frequency = 0;
  std::uint8_t queue = 0;
};

class Core {
 public:
  Core(std::size_t capacity, std::size_t max_entries)
      : capacity_(capacity), max_entries_(std::max<std::size_t>(1, max_entries)),
        slots_(new Slot[max_entries_]),
        bucket_count_(next_power_of_two(std::max<std::size_t>(4, max_entries_ * 2U))),
        buckets_(new Index[bucket_count_]), free_head_(max_entries_ ? 0U : kInvalid) {
    std::fill_n(buckets_.get(), bucket_count_, kInvalid);
    for (std::size_t i = 0; i < max_entries_; ++i) {
      slots_[i].next = (i + 1U < max_entries_) ? static_cast<Index>(i + 1U) : kInvalid;
    }
  }

  static std::size_t next_power_of_two(std::size_t n) {
    std::size_t value = 1;
    while (value < n) value <<= 1U;
    return value;
  }

  Index find(std::uint64_t key) const {
    const Index bucket = static_cast<Index>(mix64(key) & (bucket_count_ - 1U));
    for (Index i = buckets_[bucket]; i != kInvalid; i = slots_[i].hash_next) {
      if (slots_[i].state != 0 && slots_[i].key == key) return i;
    }
    return kInvalid;
  }

  Index allocate(std::uint64_t key, std::size_t bytes) {
    if (free_head_ == kInvalid) return kInvalid;
    const Index index = free_head_;
    Slot& slot = slots_[index];
    free_head_ = slot.next;
    slot.key = key;
    slot.bytes = bytes;
    slot.state = 1;
    slot.frequency = 0;
    slot.queue = 0;
    slot.prev = kInvalid;
    slot.next = kInvalid;
    const Index bucket = static_cast<Index>(mix64(key) & (bucket_count_ - 1U));
    slot.hash_next = buckets_[bucket];
    buckets_[bucket] = index;
    used_ += bytes;
    ++count_;
    return index;
  }

  void release(Index index) {
    Slot& slot = slots_[index];
    const Index bucket = static_cast<Index>(mix64(slot.key) & (bucket_count_ - 1U));
    Index* link = &buckets_[bucket];
    while (*link != kInvalid && *link != index) link = &slots_[*link].hash_next;
    if (*link == index) *link = slot.hash_next;
    used_ -= slot.bytes;
    --count_;
    slot = Slot{};
    slot.next = free_head_;
    free_head_ = index;
  }

  void clear() {
    std::fill_n(buckets_.get(), bucket_count_, kInvalid);
    used_ = 0;
    count_ = 0;
    free_head_ = max_entries_ ? 0U : kInvalid;
    for (std::size_t i = 0; i < max_entries_; ++i) {
      slots_[i] = Slot{};
      slots_[i].next = (i + 1U < max_entries_) ? static_cast<Index>(i + 1U) : kInvalid;
    }
  }

  std::size_t capacity() const { return capacity_; }
  std::size_t used() const { return used_; }
  std::size_t count() const { return count_; }
  std::size_t max_entries() const { return max_entries_; }
  Slot& slot(Index i) { return slots_[i]; }
  const Slot& slot(Index i) const { return slots_[i]; }

 private:
  std::size_t capacity_;
  std::size_t max_entries_;
  std::unique_ptr<Slot[]> slots_;
  std::size_t bucket_count_;
  std::unique_ptr<Index[]> buckets_;
  Index free_head_;
  std::size_t used_ = 0;
  std::size_t count_ = 0;
};

void list_push_front(Core& core, Index& head, Index& tail, Index index) {
  Slot& slot = core.slot(index);
  slot.prev = kInvalid;
  slot.next = head;
  if (head != kInvalid) core.slot(head).prev = index;
  else tail = index;
  head = index;
}

void list_remove(Core& core, Index& head, Index& tail, Index index) {
  Slot& slot = core.slot(index);
  if (slot.prev != kInvalid) core.slot(slot.prev).next = slot.next;
  else head = slot.next;
  if (slot.next != kInvalid) core.slot(slot.next).prev = slot.prev;
  else tail = slot.prev;
  slot.prev = kInvalid;
  slot.next = kInvalid;
}

void list_move_front(Core& core, Index& head, Index& tail, Index index) {
  if (head == index) return;
  list_remove(core, head, tail, index);
  list_push_front(core, head, tail, index);
}

void list_push_back(Core& core, Index& head, Index& tail, Index index) {
  Slot& slot = core.slot(index);
  slot.next = kInvalid;
  slot.prev = tail;
  if (tail != kInvalid) core.slot(tail).next = index;
  else head = index;
  tail = index;
}

}  // namespace

struct LruCache::Impl {
  explicit Impl(std::size_t capacity, std::size_t max_entries) : core(capacity, max_entries) {}
  Core core;
  Index head = kInvalid;
  Index tail = kInvalid;
  CacheStats stats{};

  void evict_tail() {
    if (tail == kInvalid) return;
    const Index victim = tail;
    list_remove(core, head, tail, victim);
    core.release(victim);
    ++stats.evictions;
  }
};

LruCache::LruCache(std::size_t capacity_bytes, std::size_t max_entries)
    : impl_(std::make_unique<Impl>(capacity_bytes, max_entries)) {}
LruCache::~LruCache() = default;

bool LruCache::access(std::uint64_t key, std::size_t bytes, Phase, std::uint32_t) {
  Impl& p = *impl_;
  if (bytes == 0) {
    ++p.stats.misses;
    ++p.stats.rejected;
    return false;
  }
  const Index existing = p.core.find(key);
  if (existing != kInvalid) {
    Slot& slot = p.core.slot(existing);
    if (bytes <= p.core.capacity()) {
      if (slot.bytes != bytes) {
        const std::size_t old_bytes = slot.bytes;
        if (bytes > slot.bytes) {
          const std::size_t extra = bytes - old_bytes;
          while (p.core.used() + extra > p.core.capacity() && p.tail != existing) p.evict_tail();
          if (p.core.used() + extra > p.core.capacity()) {
            list_remove(p.core, p.head, p.tail, existing);
            p.core.release(existing);
            ++p.stats.evictions;
            ++p.stats.misses;
            return false;
          }
          list_remove(p.core, p.head, p.tail, existing);
          p.core.release(existing);
          const Index replacement = p.core.allocate(key, bytes);
          list_push_front(p.core, p.head, p.tail, replacement);
        } else {
          // Shrinking an item is uncommon and is handled with a replacement to keep accounting exact.
          list_remove(p.core, p.head, p.tail, existing);
          p.core.release(existing);
          const Index replacement = p.core.allocate(key, bytes);
          list_push_front(p.core, p.head, p.tail, replacement);
        }
      } else {
        list_move_front(p.core, p.head, p.tail, existing);
      }
      ++p.stats.hits;
      return true;
    }
  }

  ++p.stats.misses;
  if (bytes > p.core.capacity()) {
    ++p.stats.rejected;
    return false;
  }
  while (p.core.used() + bytes > p.core.capacity() || p.core.count() >= p.core.max_entries()) {
    if (p.tail == kInvalid) break;
    p.evict_tail();
  }
  const Index inserted = p.core.allocate(key, bytes);
  if (inserted == kInvalid) {
    ++p.stats.rejected;
    return false;
  }
  list_push_front(p.core, p.head, p.tail, inserted);
  ++p.stats.admissions;
  return false;
}

bool LruCache::contains(std::uint64_t key) const { return impl_->core.find(key) != kInvalid; }
void LruCache::clear() { impl_->core.clear(); impl_->head = impl_->tail = kInvalid; impl_->stats = {}; }
std::size_t LruCache::size_bytes() const { return impl_->core.used(); }
std::size_t LruCache::capacity_bytes() const { return impl_->core.capacity(); }
std::size_t LruCache::entry_count() const { return impl_->core.count(); }
CacheStats LruCache::stats() const { return impl_->stats; }
std::string_view LruCache::name() const { return "LRU"; }

struct WTinyLfuCache::Impl {
  Impl(std::size_t capacity, std::size_t max_entries, std::size_t width)
      : core(capacity, max_entries), sketch_width(std::max<std::size_t>(16, width)),
        sketch(new std::uint8_t[sketch_width * 4U]),
        window_cap(std::min(capacity, std::max<std::size_t>(1, capacity / 10U))),
        protected_cap(std::min(capacity - window_cap, capacity * 8U / 10U)) {
    std::fill_n(sketch.get(), sketch_width * 4U, 0);
  }
  Core core;
  Index window_head = kInvalid, window_tail = kInvalid;
  Index probation_head = kInvalid, probation_tail = kInvalid;
  Index protected_head = kInvalid, protected_tail = kInvalid;
  std::size_t window_bytes = 0, probation_bytes = 0, protected_bytes = 0;
  std::size_t sketch_width;
  std::unique_ptr<std::uint8_t[]> sketch;
  std::size_t window_cap;
  std::size_t protected_cap;
  std::uint64_t sketch_updates = 0;
  CacheStats stats{};

  std::uint8_t frequency(std::uint64_t key) const {
    std::uint8_t result = 15;
    for (std::size_t depth = 0; depth < 4; ++depth) {
      const std::size_t index = static_cast<std::size_t>(mix64(key + depth * 0x9e3779b97f4a7c15ULL) % sketch_width);
      result = std::min<std::uint8_t>(result, static_cast<std::uint8_t>(sketch[depth * sketch_width + index] & 0x0fU));
    }
    return result;
  }

  void increment(std::uint64_t key) {
    ++sketch_updates;
    for (std::size_t depth = 0; depth < 4; ++depth) {
      const std::size_t index = static_cast<std::size_t>(mix64(key + depth * 0x9e3779b97f4a7c15ULL) % sketch_width);
      auto& value = sketch[depth * sketch_width + index];
      if (value < 15) ++value;
    }
    if ((sketch_updates & 4095U) == 0) {
      for (std::size_t i = 0; i < sketch_width * 4U; ++i) sketch[i] = static_cast<std::uint8_t>(sketch[i] >> 1U);
    }
  }

  std::size_t effective_window_cap(std::uint32_t burst) const {
    if (burst >= 3) return std::min(window_cap, std::max<std::size_t>(1, core.capacity() / 20U));
    return window_cap;
  }

  void release_from(Index index, Index& head, Index& tail, std::size_t& bytes) {
    bytes -= core.slot(index).bytes;
    list_remove(core, head, tail, index);
    core.release(index);
  }

  void demote_protected_tail() {
    if (protected_tail == kInvalid) return;
    const Index index = protected_tail;
    protected_bytes -= core.slot(index).bytes;
    list_remove(core, protected_head, protected_tail, index);
    core.slot(index).queue = 2;
    probation_bytes += core.slot(index).bytes;
    list_push_front(core, probation_head, probation_tail, index);
  }

  void promote_to_protected(Index index) {
    probation_bytes -= core.slot(index).bytes;
    list_remove(core, probation_head, probation_tail, index);
    core.slot(index).queue = 3;
    protected_bytes += core.slot(index).bytes;
    list_push_front(core, protected_head, protected_tail, index);
    while (protected_bytes > protected_cap && protected_tail != kInvalid) demote_protected_tail();
  }

  void evict_probation_tail() {
    if (probation_tail == kInvalid) return;
    const Index victim = probation_tail;
    release_from(victim, probation_head, probation_tail, probation_bytes);
    ++stats.evictions;
  }

  void evict_window_tail(std::uint32_t burst, Phase phase) {
    if (window_tail == kInvalid) return;
    const Index candidate = window_tail;
    window_bytes -= core.slot(candidate).bytes;
    list_remove(core, window_head, window_tail, candidate);
    const std::uint8_t candidate_frequency = frequency(core.slot(candidate).key);
    const Index victim = probation_tail;
    const bool burst_guard = phase == Phase::Prefill && burst >= 3;
    if (victim == kInvalid || (!burst_guard && candidate_frequency >= frequency(core.slot(victim).key)) ||
        (burst_guard && candidate_frequency > frequency(core.slot(victim).key))) {
      if (victim != kInvalid) evict_probation_tail();
      core.slot(candidate).queue = 2;
      probation_bytes += core.slot(candidate).bytes;
      list_push_front(core, probation_head, probation_tail, candidate);
    } else {
      core.release(candidate);
      ++stats.rejected;
    }
  }

  void make_room(std::size_t bytes) {
    while (core.used() + bytes > core.capacity() || core.count() >= core.max_entries()) {
      if (probation_tail != kInvalid) evict_probation_tail();
      else if (window_tail != kInvalid) {
        const Index victim = window_tail;
        window_bytes -= core.slot(victim).bytes;
        list_remove(core, window_head, window_tail, victim);
        core.release(victim);
        ++stats.evictions;
      } else if (protected_tail != kInvalid) {
        const Index victim = protected_tail;
        protected_bytes -= core.slot(victim).bytes;
        list_remove(core, protected_head, protected_tail, victim);
        core.release(victim);
        ++stats.evictions;
      } else {
        break;
      }
    }
  }
};

WTinyLfuCache::WTinyLfuCache(std::size_t capacity_bytes, std::size_t max_entries,
                             std::size_t sketch_width)
    : impl_(std::make_unique<Impl>(capacity_bytes, max_entries, sketch_width)) {}
WTinyLfuCache::~WTinyLfuCache() = default;

bool WTinyLfuCache::access(std::uint64_t key, std::size_t bytes, Phase phase,
                           std::uint32_t burst) {
  Impl& p = *impl_;
  if (bytes == 0) {
    ++p.stats.misses;
    ++p.stats.rejected;
    return false;
  }
  const Index existing = p.core.find(key);
  if (existing != kInvalid) {
    ++p.stats.hits;
    p.increment(key);
    Slot& slot = p.core.slot(existing);
    if (slot.queue == 1) {
      p.window_bytes -= slot.bytes;
      list_move_front(p.core, p.window_head, p.window_tail, existing);
      p.window_bytes += slot.bytes;
    } else if (slot.queue == 2) {
      p.promote_to_protected(existing);
    } else {
      list_move_front(p.core, p.protected_head, p.protected_tail, existing);
    }
    return true;
  }
  ++p.stats.misses;
  p.increment(key);
  if (bytes > p.core.capacity()) {
    ++p.stats.rejected;
    return false;
  }
  p.make_room(bytes);
  const Index index = p.core.allocate(key, bytes);
  if (index == kInvalid) {
    ++p.stats.rejected;
    return false;
  }
  p.core.slot(index).queue = 1;
  p.window_bytes += bytes;
  list_push_front(p.core, p.window_head, p.window_tail, index);
  ++p.stats.admissions;
  const std::size_t target = p.effective_window_cap(burst);
  while (p.window_bytes > target && p.window_tail != kInvalid) p.evict_window_tail(burst, phase);
  return false;
}

bool WTinyLfuCache::contains(std::uint64_t key) const { return impl_->core.find(key) != kInvalid; }
void WTinyLfuCache::clear() {
  impl_->core.clear();
  impl_->window_head = impl_->window_tail = kInvalid;
  impl_->probation_head = impl_->probation_tail = kInvalid;
  impl_->protected_head = impl_->protected_tail = kInvalid;
  impl_->window_bytes = impl_->probation_bytes = impl_->protected_bytes = 0;
  std::fill_n(impl_->sketch.get(), impl_->sketch_width * 4U, 0);
  impl_->sketch_updates = 0;
  impl_->stats = {};
}
std::size_t WTinyLfuCache::size_bytes() const { return impl_->core.used(); }
std::size_t WTinyLfuCache::capacity_bytes() const { return impl_->core.capacity(); }
std::size_t WTinyLfuCache::entry_count() const { return impl_->core.count(); }
CacheStats WTinyLfuCache::stats() const { return impl_->stats; }
std::string_view WTinyLfuCache::name() const { return "W-TinyLFU"; }

struct S3FifoCache::Impl {
  struct Ghost {
    std::uint64_t key = 0;
    Index next = kInvalid;
    Index prev = kInvalid;
    Index hash_next = kInvalid;
    bool used = false;
  };

  Impl(std::size_t capacity, std::size_t max_entries, std::size_t ghost_count)
      : core(capacity, max_entries),
        small_cap(capacity == 0 ? 0 : (capacity == 1 ? 0 : std::min(capacity, std::max<std::size_t>(1, capacity / 4U)))),
        main_cap(capacity),
        ghost_capacity(std::max<std::size_t>(1, ghost_count ? ghost_count : max_entries * 2U)),
        ghosts(new Ghost[ghost_capacity]),
        ghost_bucket_count(Core::next_power_of_two(std::max<std::size_t>(4, ghost_capacity * 2U))),
        ghost_buckets(new Index[ghost_bucket_count]), ghost_free(ghost_capacity ? 0U : kInvalid) {
    std::fill_n(ghost_buckets.get(), ghost_bucket_count, kInvalid);
    for (std::size_t i = 0; i < ghost_capacity; ++i)
      ghosts[i].next = (i + 1U < ghost_capacity) ? static_cast<Index>(i + 1U) : kInvalid;
  }
  Core core;
  Index small_head = kInvalid, small_tail = kInvalid;
  Index main_head = kInvalid, main_tail = kInvalid;
  std::size_t small_bytes = 0, main_bytes = 0;
  std::size_t small_cap, main_cap;
  std::size_t ghost_capacity;
  std::unique_ptr<Ghost[]> ghosts;
  std::size_t ghost_bucket_count;
  std::unique_ptr<Index[]> ghost_buckets;
  Index ghost_head = kInvalid, ghost_tail = kInvalid, ghost_free;
  CacheStats stats{};

  Index find_ghost(std::uint64_t key) const {
    const Index bucket = static_cast<Index>(mix64(key) & (ghost_bucket_count - 1U));
    for (Index i = ghost_buckets[bucket]; i != kInvalid; i = ghosts[i].hash_next)
      if (ghosts[i].used && ghosts[i].key == key) return i;
    return kInvalid;
  }

  void remove_ghost(Index index) {
    Ghost& ghost = ghosts[index];
    const Index bucket = static_cast<Index>(mix64(ghost.key) & (ghost_bucket_count - 1U));
    Index* link = &ghost_buckets[bucket];
    while (*link != kInvalid && *link != index) link = &ghosts[*link].hash_next;
    if (*link == index) *link = ghost.hash_next;
    if (ghost.prev != kInvalid) ghosts[ghost.prev].next = ghost.next;
    else ghost_head = ghost.next;
    if (ghost.next != kInvalid) ghosts[ghost.next].prev = ghost.prev;
    else ghost_tail = ghost.prev;
    ghost = Ghost{};
    ghost.next = ghost_free;
    ghost_free = index;
  }

  void add_ghost(std::uint64_t key) {
    const Index old = find_ghost(key);
    if (old != kInvalid) remove_ghost(old);
    if (ghost_free == kInvalid && ghost_tail != kInvalid) remove_ghost(ghost_tail);
    if (ghost_free == kInvalid) return;
    const Index index = ghost_free;
    Ghost& ghost = ghosts[index];
    ghost_free = ghost.next;
    ghost.key = key;
    ghost.used = true;
    ghost.prev = kInvalid;
    ghost.next = ghost_head;
    if (ghost_head != kInvalid) ghosts[ghost_head].prev = index;
    else ghost_tail = index;
    ghost_head = index;
    const Index bucket = static_cast<Index>(mix64(key) & (ghost_bucket_count - 1U));
    ghost.hash_next = ghost_buckets[bucket];
    ghost_buckets[bucket] = index;
  }

  void release_from(Index index, Index& head, Index& tail, std::size_t& bytes, bool ghost) {
    const std::uint64_t key = core.slot(index).key;
    bytes -= core.slot(index).bytes;
    list_remove(core, head, tail, index);
    core.release(index);
    if (ghost) add_ghost(key);
    ++stats.evictions;
  }

  void make_main_room(std::size_t bytes) {
    while (main_bytes + bytes > main_cap) {
      if (main_tail == kInvalid) break;
      const Index victim = main_tail;
      Slot& slot = core.slot(victim);
      if (slot.frequency != 0) {
        --slot.frequency;
        list_move_front(core, main_head, main_tail, victim);
      } else {
        release_from(victim, main_head, main_tail, main_bytes, true);
      }
    }
  }

  void promote(Index index) {
    const std::size_t bytes = core.slot(index).bytes;
    small_bytes -= bytes;
    list_remove(core, small_head, small_tail, index);
    make_main_room(bytes);
    core.slot(index).queue = 2;
    main_bytes += bytes;
    list_push_back(core, main_head, main_tail, index);
  }

  void evict_small_tail() {
    if (small_tail == kInvalid) return;
    const Index victim = small_tail;
    if (core.slot(victim).frequency != 0) {
      core.slot(victim).frequency = static_cast<std::uint8_t>(std::min<int>(3, core.slot(victim).frequency + 1));
      promote(victim);
    } else {
      release_from(victim, small_head, small_tail, small_bytes, false);
    }
  }

  void make_slot_room() {
    while (core.count() >= core.max_entries()) {
      if (small_tail != kInvalid) evict_small_tail();
      else if (main_tail != kInvalid) release_from(main_tail, main_head, main_tail, main_bytes, true);
      else break;
    }
  }

  void make_global_room(std::size_t bytes) {
    while (core.used() + bytes > core.capacity()) {
      if (small_tail != kInvalid) evict_small_tail();
      else if (main_tail != kInvalid) release_from(main_tail, main_head, main_tail, main_bytes, true);
      else break;
    }
  }

  void insert_small(std::uint64_t key, std::size_t bytes, std::uint32_t burst) {
    make_slot_room();
    make_global_room(bytes);
    const Index index = core.allocate(key, bytes);
    if (index == kInvalid) {
      ++stats.rejected;
      return;
    }
    core.slot(index).queue = 1;
    small_bytes += bytes;
    list_push_back(core, small_head, small_tail, index);
    ++stats.admissions;
    const std::size_t target = (burst >= 3) ? std::min(small_cap, std::max<std::size_t>(1, core.capacity() / 20U)) : small_cap;
    while (small_bytes > target && small_tail != kInvalid) evict_small_tail();
  }

  void insert_main(std::uint64_t key, std::size_t bytes) {
    make_slot_room();
    make_global_room(bytes);
    make_main_room(bytes);
    const Index index = core.allocate(key, bytes);
    if (index == kInvalid) {
      ++stats.rejected;
      return;
    }
    core.slot(index).queue = 2;
    main_bytes += bytes;
    list_push_back(core, main_head, main_tail, index);
    ++stats.admissions;
  }
};

S3FifoCache::S3FifoCache(std::size_t capacity_bytes, std::size_t max_entries,
                         std::size_t ghost_entries)
    : impl_(std::make_unique<Impl>(capacity_bytes, max_entries, ghost_entries)) {}
S3FifoCache::~S3FifoCache() = default;

bool S3FifoCache::access(std::uint64_t key, std::size_t bytes, Phase phase,
                         std::uint32_t burst) {
  Impl& p = *impl_;
  if (bytes == 0) {
    ++p.stats.misses;
    ++p.stats.rejected;
    return false;
  }
  const Index existing = p.core.find(key);
  if (existing != kInvalid) {
    ++p.stats.hits;
    Slot& slot = p.core.slot(existing);
    if (slot.frequency < 3) ++slot.frequency;
    if (slot.queue == 2 && slot.frequency > 1) list_move_front(p.core, p.main_head, p.main_tail, existing);
    return true;
  }
  ++p.stats.misses;
  if (bytes > p.core.capacity()) {
    ++p.stats.rejected;
    return false;
  }
  const Index ghost = p.find_ghost(key);
  if (ghost != kInvalid) {
    p.remove_ghost(ghost);
    p.insert_main(key, bytes);
  } else {
    p.insert_small(key, bytes, phase == Phase::Prefill ? burst : 0);
  }
  return false;
}

bool S3FifoCache::contains(std::uint64_t key) const { return impl_->core.find(key) != kInvalid; }
void S3FifoCache::clear() {
  Impl& p = *impl_;
  p.core.clear();
  p.small_head = p.small_tail = p.main_head = p.main_tail = kInvalid;
  p.small_bytes = p.main_bytes = 0;
  std::fill_n(p.ghost_buckets.get(), p.ghost_bucket_count, kInvalid);
  p.ghost_head = p.ghost_tail = kInvalid;
  p.ghost_free = p.ghost_capacity ? 0U : kInvalid;
  for (std::size_t i = 0; i < p.ghost_capacity; ++i) {
    p.ghosts[i] = Impl::Ghost{};
    p.ghosts[i].next = (i + 1U < p.ghost_capacity) ? static_cast<Index>(i + 1U) : kInvalid;
  }
  p.stats = {};
}
std::size_t S3FifoCache::size_bytes() const { return impl_->core.used(); }
std::size_t S3FifoCache::capacity_bytes() const { return impl_->core.capacity(); }
std::size_t S3FifoCache::entry_count() const { return impl_->core.count(); }
CacheStats S3FifoCache::stats() const { return impl_->stats; }
std::string_view S3FifoCache::name() const { return "S3-FIFO"; }

PhaseAwareGuard::PhaseAwareGuard(TierCachePolicy& policy, std::uint32_t burst_threshold)
    : policy_(&policy), threshold_(std::max<std::uint32_t>(1, burst_threshold)),
      label_("Guard+") {
  label_ += policy.name();
}

bool PhaseAwareGuard::access(std::uint64_t key, std::size_t bytes, Phase phase,
                             std::uint32_t) {
  if (phase == Phase::Prefill) ++prefill_run_;
  else prefill_run_ = 0;
  if (phase == Phase::Prefill && prefill_run_ >= threshold_ && !policy_->contains(key)) {
    ++bypassed_;
    return false;
  }
  return policy_->access(key, bytes, phase, prefill_run_);
}
bool PhaseAwareGuard::contains(std::uint64_t key) const { return policy_->contains(key); }
void PhaseAwareGuard::clear() { policy_->clear(); prefill_run_ = 0; bypassed_ = 0; }
std::size_t PhaseAwareGuard::size_bytes() const { return policy_->size_bytes(); }
std::size_t PhaseAwareGuard::capacity_bytes() const { return policy_->capacity_bytes(); }
std::size_t PhaseAwareGuard::entry_count() const { return policy_->entry_count(); }
CacheStats PhaseAwareGuard::stats() const { return policy_->stats(); }
std::string_view PhaseAwareGuard::name() const { return label_; }
std::uint64_t PhaseAwareGuard::bypassed_prefill() const { return bypassed_; }

std::vector<TraceEvent> generate_trace(const TraceGeneratorConfig& config) {
  std::vector<TraceEvent> trace;
  trace.reserve(config.decode_operations + config.decode_operations / std::max<std::size_t>(1, config.prefill_period) * config.prefill_burst);
  std::vector<double> cumulative(config.hot_decode_keys);
  double total = 0.0;
  for (std::size_t i = 0; i < config.hot_decode_keys; ++i) {
    total += 1.0 / std::pow(static_cast<double>(i + 1), config.zipf_alpha);
    cumulative[i] = total;
  }
  std::uint64_t state = config.seed;
  auto random_unit = [&]() {
    state ^= state << 7U;
    state ^= state >> 9U;
    state ^= state << 8U;
    return static_cast<double>(state & 0xffffffffULL) / 4294967296.0;
  };
  std::size_t scan_offset = 0;
  std::size_t decode_count = 0;
  while (decode_count < config.decode_operations) {
    if (config.prefill_period != 0 && decode_count != 0 && decode_count % config.prefill_period == 0) {
      for (std::size_t j = 0; j < config.prefill_burst; ++j) {
        trace.push_back({Phase::Prefill,
                         1'000'000ULL + static_cast<std::uint64_t>((scan_offset + j) % std::max<std::size_t>(1, config.prefill_span)),
                         config.entry_size_bytes});
      }
      scan_offset = (scan_offset + config.prefill_burst) % std::max<std::size_t>(1, config.prefill_span);
    }
    const double draw = random_unit() * total;
    const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), draw);
    const std::size_t rank = static_cast<std::size_t>(it - cumulative.begin());
    trace.push_back({Phase::Decode, static_cast<std::uint64_t>(rank), config.entry_size_bytes});
    ++decode_count;
  }
  return trace;
}

namespace {
struct OracleState {
  std::size_t position = 0;
  std::vector<std::uint64_t> keys;
  bool operator==(const OracleState& other) const { return position == other.position && keys == other.keys; }
};
struct OracleStateHash {
  std::size_t operator()(const OracleState& state) const {
    std::uint64_t value = mix64(state.position);
    for (std::uint64_t key : state.keys) value = mix64(value ^ key);
    return static_cast<std::size_t>(value);
  }
};
}

OracleResult BeladyOracle::evaluate(const std::vector<TraceEvent>& trace, std::size_t capacity_bytes) {
  OracleResult result;
  result.accesses = trace.size();
  if (trace.empty() || capacity_bytes == 0) return result;
  std::unordered_map<std::uint64_t, std::size_t> sizes;
  bool uniform = true;
  std::size_t common_size = trace.front().size_bytes;
  for (const auto& event : trace) {
    sizes.emplace(event.key, event.size_bytes);
    if (event.size_bytes != common_size) uniform = false;
  }

  if (uniform && common_size != 0) {
    const std::size_t slots = capacity_bytes / common_size;
    if (slots == 0) return result;
    std::vector<std::uint64_t> cache;
    cache.reserve(slots);
    for (std::size_t pos = 0; pos < trace.size(); ++pos) {
      const std::uint64_t key = trace[pos].key;
      if (std::find(cache.begin(), cache.end(), key) != cache.end()) {
        ++result.hits;
        continue;
      }
      if (cache.size() == slots) {
        std::size_t victim = 0;
        std::size_t farthest = 0;
        for (std::size_t i = 0; i < cache.size(); ++i) {
          std::size_t next = trace.size();
          for (std::size_t j = pos + 1; j < trace.size(); ++j) {
            if (trace[j].key == cache[i]) { next = j; break; }
          }
          if (next > farthest) { farthest = next; victim = i; }
        }
        cache[victim] = key;
      } else {
        cache.push_back(key);
      }
    }
    result.hit_rate = static_cast<double>(result.hits) / static_cast<double>(result.accesses);
    return result;
  }

  std::unordered_map<OracleState, std::uint64_t, OracleStateHash> memo;
  std::function<std::uint64_t(std::size_t, const std::vector<std::uint64_t>&)> solve =
      [&](std::size_t position, const std::vector<std::uint64_t>& cache) -> std::uint64_t {
    if (position == trace.size()) return 0;
    OracleState state{position, cache};
    const auto memo_it = memo.find(state);
    if (memo_it != memo.end()) return memo_it->second;
    const auto& event = trace[position];
    if (std::find(cache.begin(), cache.end(), event.key) != cache.end()) {
      const std::uint64_t value = 1U + solve(position + 1, cache);
      memo.emplace(std::move(state), value);
      return value;
    }
    std::vector<std::uint64_t> candidates = cache;
    candidates.push_back(event.key);
    std::uint64_t best = 0;
    std::vector<std::uint64_t> next;
    next.reserve(candidates.size());
    std::function<void(std::size_t, std::size_t)> enumerate = [&](std::size_t index, std::size_t used) {
      if (index == candidates.size()) {
        std::vector<std::uint64_t> canonical = next;
        std::sort(canonical.begin(), canonical.end());
        best = std::max(best, solve(position + 1, canonical));
        return;
      }
      enumerate(index + 1, used);
      const std::size_t item_size = sizes[candidates[index]];
      if (used + item_size <= capacity_bytes) {
        next.push_back(candidates[index]);
        enumerate(index + 1, used + item_size);
        next.pop_back();
      }
    };
    enumerate(0, 0);
    memo.emplace(std::move(state), best);
    return best;
  };
  result.hits = solve(0, {});
  result.hit_rate = static_cast<double>(result.hits) / static_cast<double>(result.accesses);
  return result;
}

BenchmarkResult benchmark_policy(TierCachePolicy& policy, const std::vector<TraceEvent>& trace) {
  const auto start = std::chrono::steady_clock::now();
  std::uint64_t all_hits = 0, all_accesses = 0, decode_hits = 0, decode_accesses = 0;
  std::array<std::uint64_t, 64> protected_keys{};
  std::size_t protected_count = 0;
  for (const auto& event : trace) {
    const bool hit = policy.access(event.key, event.size_bytes, event.phase);
    ++all_accesses;
    if (hit) ++all_hits;
    if (event.phase == Phase::Decode) {
      ++decode_accesses;
      if (hit) ++decode_hits;
      if (protected_count < protected_keys.size() &&
          std::find(protected_keys.begin(), protected_keys.begin() + protected_count, event.key) == protected_keys.begin() + protected_count) {
        protected_keys[protected_count++] = event.key;
      }
    }
  }
  const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::size_t retained = 0;
  for (std::size_t i = 0; i < protected_count; ++i) if (policy.contains(protected_keys[i])) ++retained;
  BenchmarkResult result;
  result.policy = policy.name();
  result.hit_rate = all_accesses == 0 ? 0.0 : static_cast<double>(all_hits) / static_cast<double>(all_accesses);
  result.decode_hit_rate = decode_accesses == 0 ? 0.0 : static_cast<double>(decode_hits) / static_cast<double>(decode_accesses);
  result.protected_decode_retention = protected_count == 0 ? 0.0 : static_cast<double>(retained) / static_cast<double>(protected_count);
  result.operations_per_second = elapsed == 0.0 ? 0.0 : static_cast<double>(all_accesses) / elapsed;
  result.stats = policy.stats();
  return result;
}

}  // namespace tier_cache
