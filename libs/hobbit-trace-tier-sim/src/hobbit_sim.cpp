// MIT License. See the repository LICENSE file.
#include "hobbit_sim.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace hobbit {
namespace {

std::uint64_t mix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}

std::size_t key_id(std::size_t layer, std::size_t expert, std::size_t experts) noexcept {
  return layer * experts + expert;
}

void validate_dimensions(const Trace& trace, const SimulatorConfig& config) {
  if (trace.layers != config.layers || trace.experts != config.experts) {
    throw std::invalid_argument("trace dimensions do not match simulator configuration");
  }
}

}  // namespace

Trace generate_trace(const TracePattern& pattern) {
  if (pattern.layers == 0 || pattern.experts == 0 || pattern.top_k == 0) {
    throw std::invalid_argument("trace dimensions must be non-zero");
  }
  Trace trace;
  trace.layers = pattern.layers;
  trace.experts = pattern.experts;
  trace.batches = pattern.batches;
  trace.tokens_per_batch = pattern.tokens_per_batch;
  trace.top_k = pattern.top_k;
  const std::size_t count = pattern.batches * pattern.layers * pattern.tokens_per_batch * pattern.top_k;
  trace.events.reserve(count);

  for (std::size_t batch = 0; batch < pattern.batches; ++batch) {
    for (std::size_t layer = 0; layer < pattern.layers; ++layer) {
      const double requested_skew = pattern.layer_skew.empty()
          ? (0.18 + 0.70 * static_cast<double>((layer * 37U) % 17U) / 16.0)
          : pattern.layer_skew[layer % pattern.layer_skew.size()];
      const double skew = std::clamp(requested_skew, 0.0, 1.0);
      const std::size_t local_span = std::max<std::size_t>(
          1, static_cast<std::size_t>(std::ceil((1.0 - skew) * static_cast<double>(pattern.experts))));
      for (std::size_t token = 0; token < pattern.tokens_per_batch; ++token) {
        for (std::size_t rank = 0; rank < pattern.top_k; ++rank) {
          const std::uint64_t salt = pattern.seed ^
              (static_cast<std::uint64_t>(batch) * 0x100000001b3ULL) ^
              (static_cast<std::uint64_t>(layer) * 0x9e3779b97f4a7c15ULL) ^
              (static_cast<std::uint64_t>(token) * 0xd1b54a32d192ed03ULL) ^
              (static_cast<std::uint64_t>(rank) * 0x94d049bb133111ebULL);
          const std::uint64_t random = mix64(salt);
          const bool local = (random % 10000U) < static_cast<std::uint64_t>(skew * 10000.0);
          std::size_t expert;
          if (local) {
            const std::size_t rotating = (batch * 17U + token * 13U + rank * 7U + layer * 3U) % local_span;
            expert = (rotating + static_cast<std::size_t>(random >> 32U) % local_span) % pattern.experts;
          } else {
            expert = static_cast<std::size_t>(random % pattern.experts);
          }
          trace.events.push_back(TraceEvent{static_cast<std::uint32_t>(layer),
                                            static_cast<std::uint32_t>(expert)});
        }
      }
    }
  }
  return trace;
}

std::uint64_t Allocation::vram_bytes() const noexcept {
  std::uint64_t total = 0;
  const std::size_t layers = std::min(k_hot.size(), k_lru.size());
  for (std::size_t layer = 0; layer < layers; ++layer) {
    total += static_cast<std::uint64_t>(k_hot[layer]) * bytes_hot;
    total += static_cast<std::uint64_t>(k_lru[layer]) * bytes_cold;
  }
  return total;
}

bool Allocation::valid_for(std::size_t layers, std::size_t min_dyn_vram,
                           std::uint64_t budget) const noexcept {
  if (k_hot.size() != layers || k_lru.size() != layers || bytes_hot == 0 || bytes_cold == 0) {
    return false;
  }
  for (std::size_t layer = 0; layer < layers; ++layer) {
    if (k_lru[layer] < min_dyn_vram) return false;
  }
  return vram_bytes() <= budget;
}

LRUCache::LRUCache(std::size_t key_count, std::size_t capacity)
    : capacity_(capacity), slot_of_(key_count, -1), prev_(capacity, -1), next_(capacity, -1),
      slot_key_(capacity, 0) {}

void LRUCache::unlink(std::int32_t slot) noexcept {
  const std::int32_t before = prev_[static_cast<std::size_t>(slot)];
  const std::int32_t after = next_[static_cast<std::size_t>(slot)];
  if (before >= 0) next_[static_cast<std::size_t>(before)] = after;
  else head_ = after;
  if (after >= 0) prev_[static_cast<std::size_t>(after)] = before;
  else tail_ = before;
  prev_[static_cast<std::size_t>(slot)] = -1;
  next_[static_cast<std::size_t>(slot)] = -1;
}

void LRUCache::link_front(std::int32_t slot) noexcept {
  const std::int32_t old_head = head_;
  prev_[static_cast<std::size_t>(slot)] = -1;
  next_[static_cast<std::size_t>(slot)] = old_head;
  if (old_head >= 0) prev_[static_cast<std::size_t>(old_head)] = slot;
  else tail_ = slot;
  head_ = slot;
}

void LRUCache::move_front(std::int32_t slot) noexcept {
  if (head_ != slot) {
    unlink(slot);
    link_front(slot);
  }
}

bool LRUCache::access(std::size_t key) noexcept {
  const std::int32_t found = slot_of_[key];
  if (found >= 0) {
    move_front(found);
    return true;
  }
  if (capacity_ == 0) return false;
  std::int32_t slot;
  if (used_ < capacity_) {
    slot = static_cast<std::int32_t>(used_++);
  } else {
    slot = tail_;
    const std::size_t old_key = slot_key_[static_cast<std::size_t>(slot)];
    slot_of_[old_key] = -1;
    unlink(slot);
  }
  slot_key_[static_cast<std::size_t>(slot)] = static_cast<std::uint32_t>(key);
  slot_of_[key] = slot;
  link_front(slot);
  return false;
}

void LRUCache::reset() noexcept {
  std::fill(slot_of_.begin(), slot_of_.end(), -1);
  std::fill(prev_.begin(), prev_.end(), -1);
  std::fill(next_.begin(), next_.end(), -1);
  head_ = -1;
  tail_ = -1;
  used_ = 0;
}

ARCCache::ARCCache(std::size_t key_count, std::size_t capacity)
    : capacity_(capacity), slot_of_(key_count, -1), prev_(key_count, -1), next_(key_count, -1),
      state_(key_count, NONE) {}

void ARCCache::unlink(List list, std::int32_t key) noexcept {
  const std::size_t index = static_cast<std::size_t>(key);
  const std::size_t li = static_cast<std::size_t>(list);
  const std::int32_t before = prev_[index];
  const std::int32_t after = next_[index];
  if (before >= 0) next_[static_cast<std::size_t>(before)] = after;
  else head_[li] = after;
  if (after >= 0) prev_[static_cast<std::size_t>(after)] = before;
  else tail_[li] = before;
  prev_[index] = -1;
  next_[index] = -1;
  --list_size_[li];
  if (list == T1) --t1_size_;
  else if (list == T2) --t2_size_;
  else if (list == B1) --b1_size_;
  else --b2_size_;
}

void ARCCache::link_front(List list, std::int32_t key) noexcept {
  const std::size_t index = static_cast<std::size_t>(key);
  const std::size_t li = static_cast<std::size_t>(list);
  const std::int32_t old_head = head_[li];
  prev_[index] = -1;
  next_[index] = old_head;
  if (old_head >= 0) prev_[static_cast<std::size_t>(old_head)] = key;
  else tail_[li] = key;
  head_[li] = key;
  ++list_size_[li];
  if (list == T1) ++t1_size_;
  else if (list == T2) ++t2_size_;
  else if (list == B1) ++b1_size_;
  else ++b2_size_;
  state_[index] = static_cast<std::uint8_t>(list);
  slot_of_[index] = (list == T1 || list == T2) ? key : -1;
}

void ARCCache::move_front(List list, std::int32_t key) noexcept {
  if (head_[static_cast<std::size_t>(list)] != key) {
    unlink(list, key);
    link_front(list, key);
  }
}

void ARCCache::discard_tail(List list) noexcept {
  const std::size_t li = static_cast<std::size_t>(list);
  const std::int32_t key = tail_[li];
  if (key < 0) return;
  unlink(list, key);
  state_[static_cast<std::size_t>(key)] = NONE;
  slot_of_[static_cast<std::size_t>(key)] = -1;
}

void ARCCache::trim_ghosts() noexcept {
  // Every ARC transition adds at most one ghost entry, so one tail removal restores
  // the invariant in constant time.
  if (b1_size_ + b2_size_ > capacity_) {
    if (b2_size_ > 0) discard_tail(B2);
    else discard_tail(B1);
  }
}

void ARCCache::replace(std::size_t incoming) noexcept {
  if (capacity_ == 0) return;
  const std::uint8_t incoming_state = state_[incoming];
  if (t1_size_ > 0 && ((incoming_state == B2 && t1_size_ == p_) || t1_size_ > p_)) {
    const std::int32_t victim = tail_[static_cast<std::size_t>(T1)];
    unlink(T1, victim);
    link_front(B1, victim);
  } else if (t2_size_ > 0) {
    const std::int32_t victim = tail_[static_cast<std::size_t>(T2)];
    unlink(T2, victim);
    link_front(B2, victim);
  } else if (t1_size_ > 0) {
    const std::int32_t victim = tail_[static_cast<std::size_t>(T1)];
    unlink(T1, victim);
    link_front(B1, victim);
  }
}

bool ARCCache::access(std::size_t key) noexcept {
  if (capacity_ == 0) return false;
  const List state = static_cast<List>(state_[key]);
  if (state == T1) {
    unlink(T1, static_cast<std::int32_t>(key));
    link_front(T2, static_cast<std::int32_t>(key));
    return true;
  }
  if (state == T2) {
    move_front(T2, static_cast<std::int32_t>(key));
    return true;
  }
  if (state == B1) {
    const std::size_t delta = std::max<std::size_t>(1, b2_size_ / std::max<std::size_t>(1, b1_size_));
    p_ = std::min(capacity_, p_ + delta);
    replace(key);
    unlink(B1, static_cast<std::int32_t>(key));
    link_front(T2, static_cast<std::int32_t>(key));
    return false;
  }
  if (state == B2) {
    const std::size_t delta = std::max<std::size_t>(1, b1_size_ / std::max<std::size_t>(1, b2_size_));
    p_ = (delta > p_) ? 0 : p_ - delta;
    replace(key);
    unlink(B2, static_cast<std::int32_t>(key));
    link_front(T2, static_cast<std::int32_t>(key));
    return false;
  }

  if (t1_size_ + b1_size_ == capacity_) {
    if (t1_size_ < capacity_) discard_tail(B1);
    else discard_tail(T1);
  } else if (t1_size_ + b1_size_ < capacity_ &&
             t1_size_ + t2_size_ + b1_size_ + b2_size_ >= capacity_) {
    if (t1_size_ + t2_size_ + b1_size_ + b2_size_ >= 2 * capacity_) discard_tail(B2);
    replace(key);
  }
  link_front(T1, static_cast<std::int32_t>(key));
  trim_ghosts();
  return false;
}

void ARCCache::reset() noexcept {
  std::fill(slot_of_.begin(), slot_of_.end(), -1);
  std::fill(prev_.begin(), prev_.end(), -1);
  std::fill(next_.begin(), next_.end(), -1);
  std::fill(state_.begin(), state_.end(), NONE);
  head_ = {{-1, -1, -1, -1}};
  tail_ = {{-1, -1, -1, -1}};
  list_size_ = {{0, 0, 0, 0}};
  p_ = t1_size_ = t2_size_ = b1_size_ = b2_size_ = 0;
}

WTinyLFUCache::WTinyLFUCache(std::size_t key_count, std::size_t capacity)
    : key_count_(key_count), capacity_(capacity),
      window_capacity_(capacity == 0 ? 0 : std::max<std::size_t>(1, capacity / 5)),
      main_capacity_(capacity > window_capacity_ ? capacity - window_capacity_ : 0),
      protected_capacity_(main_capacity_ > 1 ? std::max<std::size_t>(1, (main_capacity_ * 4) / 5) : 0),
      sketch_width_(std::max<std::size_t>(64, key_count)),
      slot_of_(key_count, -1), prev_(key_count, -1), next_(key_count, -1),
      state_(key_count, NONE),
      sketch_((4 * sketch_width_ + 1) / 2, 0), doorkeeper_((key_count + 7) / 8, 0) {
  if (protected_capacity_ > main_capacity_) protected_capacity_ = main_capacity_;
}

std::uint64_t WTinyLFUCache::hash(std::size_t key, std::uint64_t seed) const noexcept {
  return mix64(static_cast<std::uint64_t>(key) ^ seed);
}

std::uint8_t WTinyLFUCache::estimate(std::size_t key) const noexcept {
  if (key >= key_count_) return 0;
  const bool door = (doorkeeper_[key >> 3U] & static_cast<std::uint8_t>(1U << (key & 7U))) != 0;
  if (!door) return 0;
  std::uint8_t minimum = 15;
  for (std::size_t row = 0; row < 4; ++row) {
    const std::size_t pos = row * sketch_width_ +
        static_cast<std::size_t>(hash(key, 0x243f6a8885a308d3ULL + row * 0x9e3779b97f4a7c15ULL) % sketch_width_);
    const std::uint8_t packed = sketch_[pos >> 1U];
    const std::uint8_t value = static_cast<std::uint8_t>((packed >> ((pos & 1U) * 4U)) & 0x0fU);
    minimum = std::min(minimum, value);
  }
  return static_cast<std::uint8_t>(std::min<unsigned>(15U, static_cast<unsigned>(minimum) + 1U));
}

void WTinyLFUCache::record(std::size_t key) noexcept {
  const std::size_t byte = key >> 3U;
  const std::uint8_t bit = static_cast<std::uint8_t>(1U << (key & 7U));
  if ((doorkeeper_[byte] & bit) == 0) {
    doorkeeper_[byte] = static_cast<std::uint8_t>(doorkeeper_[byte] | bit);
    return;
  }
  for (std::size_t row = 0; row < 4; ++row) {
    const std::size_t pos = row * sketch_width_ +
        static_cast<std::size_t>(hash(key, 0x243f6a8885a308d3ULL + row * 0x9e3779b97f4a7c15ULL) % sketch_width_);
    const std::size_t shift = (pos & 1U) * 4U;
    const std::size_t index = pos >> 1U;
    const std::uint8_t old = static_cast<std::uint8_t>((sketch_[index] >> shift) & 0x0fU);
    if (old < 15) {
      const std::uint8_t updated = static_cast<std::uint8_t>(old + 1U);
      sketch_[index] = static_cast<std::uint8_t>((sketch_[index] & static_cast<std::uint8_t>(~(0x0fU << shift))) |
                                                 static_cast<std::uint8_t>(updated << shift));
    }
  }
}

void WTinyLFUCache::age() noexcept {
  for (std::uint8_t& packed : sketch_) {
    packed = static_cast<std::uint8_t>(((packed & 0x0eU) >> 1U) | ((packed & 0xf0U) >> 1U));
  }
  std::fill(doorkeeper_.begin(), doorkeeper_.end(), 0);
}

void WTinyLFUCache::unlink(State state, std::int32_t key) noexcept {
  const std::size_t index = static_cast<std::size_t>(key);
  const std::size_t li = static_cast<std::size_t>(state - WINDOW);
  const std::int32_t before = prev_[index];
  const std::int32_t after = next_[index];
  if (before >= 0) next_[static_cast<std::size_t>(before)] = after;
  else head_[li] = after;
  if (after >= 0) prev_[static_cast<std::size_t>(after)] = before;
  else tail_[li] = before;
  prev_[index] = -1;
  next_[index] = -1;
  if (state == WINDOW) --window_size_;
  else if (state == PROBATION) --probation_size_;
  else --protected_size_;
  --size_;
  state_[index] = NONE;
  slot_of_[index] = -1;
}

void WTinyLFUCache::link_front(State state, std::int32_t key) noexcept {
  const std::size_t index = static_cast<std::size_t>(key);
  const std::size_t li = static_cast<std::size_t>(state - WINDOW);
  const std::int32_t old_head = head_[li];
  prev_[index] = -1;
  next_[index] = old_head;
  if (old_head >= 0) prev_[static_cast<std::size_t>(old_head)] = key;
  else tail_[li] = key;
  head_[li] = key;
  if (state == WINDOW) ++window_size_;
  else if (state == PROBATION) ++probation_size_;
  else ++protected_size_;
  ++size_;
  state_[index] = state;
  slot_of_[index] = key;
}

void WTinyLFUCache::move_front(State state, std::int32_t key) noexcept {
  if (head_[static_cast<std::size_t>(state - WINDOW)] != key) {
    unlink(state, key);
    link_front(state, key);
  }
}

void WTinyLFUCache::remove_key(State state, std::int32_t key) noexcept {
  if (key >= 0 && state_[static_cast<std::size_t>(key)] == state) unlink(state, key);
}

void WTinyLFUCache::admit_to_main(std::int32_t key) noexcept {
  if (main_capacity_ == 0) return;
  if (probation_size_ + protected_size_ < main_capacity_) {
    link_front(PROBATION, key);
    return;
  }
  if (probation_size_ == 0 && protected_size_ > 0) {
    const std::int32_t demote = tail_[static_cast<std::size_t>(PROTECTED) - 1U];
    unlink(PROTECTED, demote);
    link_front(PROBATION, demote);
  }
  const std::int32_t victim = tail_[static_cast<std::size_t>(PROBATION) - 1U];
  if (victim < 0) return;
  if (estimate(static_cast<std::size_t>(key)) >= estimate(static_cast<std::size_t>(victim))) {
    unlink(PROBATION, victim);
    link_front(PROBATION, key);
  }
}

bool WTinyLFUCache::access(std::size_t key) noexcept {
  record(key);
  ++operations_;
  if ((operations_ & 1023U) == 0) age();
  const State state = static_cast<State>(state_[key]);
  if (state == WINDOW) {
    move_front(WINDOW, static_cast<std::int32_t>(key));
    return true;
  }
  if (state == PROTECTED) {
    move_front(PROTECTED, static_cast<std::int32_t>(key));
    return true;
  }
  if (state == PROBATION) {
    if (protected_capacity_ == 0) {
      move_front(PROBATION, static_cast<std::int32_t>(key));
    } else {
      unlink(PROBATION, static_cast<std::int32_t>(key));
      if (protected_size_ >= protected_capacity_) {
        const std::int32_t demote = tail_[static_cast<std::size_t>(PROTECTED) - 1U];
        unlink(PROTECTED, demote);
        link_front(PROBATION, demote);
      }
      link_front(PROTECTED, static_cast<std::int32_t>(key));
    }
    return true;
  }
  if (capacity_ == 0) return false;

  if (window_size_ >= window_capacity_) {
    const std::int32_t candidate = tail_[static_cast<std::size_t>(WINDOW) - 1U];
    unlink(WINDOW, candidate);
    admit_to_main(candidate);
  }
  link_front(WINDOW, static_cast<std::int32_t>(key));
  return false;
}

void WTinyLFUCache::reset() noexcept {
  std::fill(slot_of_.begin(), slot_of_.end(), -1);
  std::fill(prev_.begin(), prev_.end(), -1);
  std::fill(next_.begin(), next_.end(), -1);
  std::fill(state_.begin(), state_.end(), NONE);
  std::fill(sketch_.begin(), sketch_.end(), 0);
  std::fill(doorkeeper_.begin(), doorkeeper_.end(), 0);
  head_ = {{-1, -1, -1}};
  tail_ = {{-1, -1, -1}};
  size_ = window_size_ = probation_size_ = protected_size_ = operations_ = 0;
}

double TierStats::latency_ms_per_round() const noexcept {
  return rounds == 0 ? 0.0 : latency_ms / static_cast<double>(rounds);
}

double TierStats::ratio(std::size_t tier) const noexcept {
  return (total == 0 || tier >= hits.size()) ? 0.0 : static_cast<double>(hits[tier]) / static_cast<double>(total);
}

bool TierStats::conserved() const noexcept {
  return total == std::accumulate(hits.begin(), hits.end(), std::uint64_t{0});
}

TieredSimulator::TieredSimulator(const SimulatorConfig& config, const Allocation& allocation)
    : config_(config), allocation_(allocation), key_count_(config.layers * config.experts),
      hot_slot_(key_count_, -1), lru_slot_(key_count_, -1), lru_head_(config.layers, -1),
      lru_tail_(config.layers, -1), lru_used_(config.layers, 0), lru_base_(config.layers, 0),
      t25_slot_(key_count_, -1), t25_prev_(config.t25_capacity, -1),
      t25_next_(config.t25_capacity, -1), t25_slot_key_(config.t25_capacity, 0),
      host_(std::monostate{}) {
  if (config.layers == 0 || config.experts == 0 || config.min_dyn_vram > config.experts ||
      allocation.k_hot.size() != config.layers || allocation.k_lru.size() != config.layers ||
      allocation.bytes_hot == 0 || allocation.bytes_cold == 0 ||
      allocation.vram_bytes() > config.total_vram_budget) {
    throw std::invalid_argument("invalid allocation or simulator configuration");
  }
  for (std::size_t layer = 0; layer < config.layers; ++layer) {
    if (allocation.k_lru[layer] < config.min_dyn_vram ||
        allocation.k_hot[layer] > config.experts || allocation.k_lru[layer] > config.experts) {
      throw std::invalid_argument("invalid per-layer VRAM capacity");
    }
    lru_base_[layer] = lru_slot_key_.size();
    lru_slot_key_.resize(lru_slot_key_.size() + allocation.k_lru[layer]);
    lru_prev_.resize(lru_slot_key_.size(), -1);
    lru_next_.resize(lru_slot_key_.size(), -1);
  }
  if (allocation.hot_experts.empty()) {
    allocation_.hot_experts.resize(config.layers);
    for (std::size_t layer = 0; layer < config.layers; ++layer) {
      const std::size_t count = std::min(allocation.k_hot[layer], config.experts);
      allocation_.hot_experts[layer].reserve(count);
      for (std::size_t expert = 0; expert < count; ++expert) allocation_.hot_experts[layer].push_back(expert);
    }
  } else if (allocation.hot_experts.size() != config.layers) {
    throw std::invalid_argument("hot expert map has wrong layer count");
  }
  for (std::size_t layer = 0; layer < config.layers; ++layer) {
    if (allocation.hot_experts[layer].size() != allocation.k_hot[layer]) {
      throw std::invalid_argument("hot expert map does not match K_hot");
    }
    for (std::size_t expert : allocation.hot_experts[layer]) {
      if (expert >= config.experts) throw std::invalid_argument("hot expert out of range");
      hot_slot_[key_id(layer, expert, config.experts)] = static_cast<std::int32_t>(expert);
    }
  }
  switch (config.host_policy) {
    case HostPolicyKind::LRU:
      host_.emplace<LRUCache>(key_count_, config.host_capacity);
      break;
    case HostPolicyKind::ARC:
      host_.emplace<ARCCache>(key_count_, config.host_capacity);
      break;
    case HostPolicyKind::WTinyLFU:
      host_.emplace<WTinyLFUCache>(key_count_, config.host_capacity);
      break;
  }
}

void TieredSimulator::unlink_lru(std::size_t layer, std::int32_t slot) noexcept {
  const std::size_t index = static_cast<std::size_t>(slot);
  const std::int32_t before = lru_prev_[index];
  const std::int32_t after = lru_next_[index];
  if (before >= 0) lru_next_[static_cast<std::size_t>(before)] = after;
  else lru_head_[layer] = after;
  if (after >= 0) lru_prev_[static_cast<std::size_t>(after)] = before;
  else lru_tail_[layer] = before;
  lru_prev_[index] = -1;
  lru_next_[index] = -1;
}

void TieredSimulator::link_lru_front(std::size_t layer, std::int32_t slot) noexcept {
  const std::size_t index = static_cast<std::size_t>(slot);
  const std::int32_t old_head = lru_head_[layer];
  lru_prev_[index] = -1;
  lru_next_[index] = old_head;
  if (old_head >= 0) lru_prev_[static_cast<std::size_t>(old_head)] = slot;
  else lru_tail_[layer] = slot;
  lru_head_[layer] = slot;
}

void TieredSimulator::move_lru_front(std::size_t layer, std::int32_t slot) noexcept {
  if (lru_head_[layer] != slot) {
    unlink_lru(layer, slot);
    link_lru_front(layer, slot);
  }
}

bool TieredSimulator::access_lru(std::size_t layer, std::size_t key) noexcept {
  const std::int32_t found = lru_slot_[key];
  if (found >= 0) {
    move_lru_front(layer, found);
    return true;
  }
  const std::size_t capacity = allocation_.k_lru[layer];
  if (capacity == 0) return false;
  std::int32_t slot;
  if (lru_used_[layer] < capacity) {
    slot = static_cast<std::int32_t>(lru_base_[layer] + lru_used_[layer]++);
  } else {
    slot = lru_tail_[layer];
    const std::size_t old_key = lru_slot_key_[static_cast<std::size_t>(slot)];
    lru_slot_[old_key] = -1;
    unlink_lru(layer, slot);
  }
  lru_slot_key_[static_cast<std::size_t>(slot)] = static_cast<std::uint32_t>(key);
  lru_slot_[key] = slot;
  link_lru_front(layer, slot);
  return false;
}

void TieredSimulator::unlink_t25(std::int32_t slot) noexcept {
  const std::size_t index = static_cast<std::size_t>(slot);
  const std::int32_t before = t25_prev_[index];
  const std::int32_t after = t25_next_[index];
  if (before >= 0) t25_next_[static_cast<std::size_t>(before)] = after;
  else t25_head_ = after;
  if (after >= 0) t25_prev_[static_cast<std::size_t>(after)] = before;
  else t25_tail_ = before;
  t25_prev_[index] = -1;
  t25_next_[index] = -1;
}

void TieredSimulator::link_t25_front(std::int32_t slot) noexcept {
  const std::size_t index = static_cast<std::size_t>(slot);
  const std::int32_t old_head = t25_head_;
  t25_prev_[index] = -1;
  t25_next_[index] = old_head;
  if (old_head >= 0) t25_prev_[static_cast<std::size_t>(old_head)] = slot;
  else t25_tail_ = slot;
  t25_head_ = slot;
}

void TieredSimulator::move_t25_front(std::int32_t slot) noexcept {
  if (t25_head_ != slot) {
    unlink_t25(slot);
    link_t25_front(slot);
  }
}

bool TieredSimulator::access_t25(std::size_t key) noexcept {
  const std::int32_t found = t25_slot_[key];
  if (found >= 0) {
    move_t25_front(found);
    return true;
  }
  if (config_.t25_capacity == 0) return false;
  std::int32_t slot;
  // Reuse the tail once full. The monotonic physical index keeps this path O(1).
  if (t25_used_ < config_.t25_capacity) {
    slot = static_cast<std::int32_t>(t25_used_++);
  } else {
    slot = t25_tail_;
    const std::size_t old_key = t25_slot_key_[static_cast<std::size_t>(slot)];
    t25_slot_[old_key] = -1;
    unlink_t25(slot);
  }
  t25_slot_key_[static_cast<std::size_t>(slot)] = static_cast<std::uint32_t>(key);
  t25_slot_[key] = slot;
  link_t25_front(slot);
  return false;
}

void TieredSimulator::reset_lru() noexcept {
  std::fill(lru_slot_.begin(), lru_slot_.end(), -1);
  std::fill(lru_prev_.begin(), lru_prev_.end(), -1);
  std::fill(lru_next_.begin(), lru_next_.end(), -1);
  std::fill(lru_head_.begin(), lru_head_.end(), -1);
  std::fill(lru_tail_.begin(), lru_tail_.end(), -1);
  std::fill(lru_used_.begin(), lru_used_.end(), 0);
}

void TieredSimulator::reset_t25() noexcept {
  std::fill(t25_slot_.begin(), t25_slot_.end(), -1);
  std::fill(t25_prev_.begin(), t25_prev_.end(), -1);
  std::fill(t25_next_.begin(), t25_next_.end(), -1);
  t25_head_ = t25_tail_ = -1;
  t25_used_ = 0;
}

void TieredSimulator::reset() noexcept {
  stats_ = TierStats{};
  reset_lru();
  reset_t25();
  std::visit([](auto& policy) {
    using Policy = std::decay_t<decltype(policy)>;
    if constexpr (!std::is_same_v<Policy, std::monostate>) policy.reset();
  }, host_);
}

TierStats TieredSimulator::replay(const Trace& trace) noexcept {
  reset();
  if (trace.layers != config_.layers || trace.experts != config_.experts) return stats_;
  stats_.rounds = trace.batches;
  for (const TraceEvent& event : trace.events) {
    if (event.layer >= config_.layers || event.expert >= config_.experts) continue;
    const std::size_t layer = event.layer;
    const std::size_t key = key_id(layer, event.expert, config_.experts);
    ++stats_.total;
    if (hot_slot_[key] >= 0) {
      ++stats_.hits[0];
      stats_.latency_ms += config_.latency.hot_ms;
    } else if (access_lru(layer, key)) {
      ++stats_.hits[1];
      stats_.latency_ms += config_.latency.lru_ms;
    } else {
      bool ram_hit = false;
      std::visit([&](auto& policy) {
        using Policy = std::decay_t<decltype(policy)>;
        if constexpr (!std::is_same_v<Policy, std::monostate>) ram_hit = policy.access(key);
      }, host_);
      if (ram_hit) {
        ++stats_.hits[2];
        stats_.latency_ms += config_.latency.ram_ms;
      } else if (access_t25(key)) {
        ++stats_.hits[3];
        stats_.latency_ms += config_.latency.t25_ms;
      } else {
        ++stats_.hits[4];
        stats_.latency_ms += config_.latency.nvme_ms;
      }
    }
  }
  return stats_;
}

namespace {

struct LayerRanks {
  std::vector<std::vector<std::size_t>> ids;
  std::vector<std::vector<std::uint64_t>> frequency;
};

LayerRanks rank_layers(const Trace& trace) {
  LayerRanks ranks;
  ranks.ids.resize(trace.layers);
  ranks.frequency.assign(trace.layers, std::vector<std::uint64_t>(trace.experts, 0));
  for (const TraceEvent& event : trace.events) {
    if (event.layer < trace.layers && event.expert < trace.experts) {
      ++ranks.frequency[event.layer][event.expert];
    }
  }
  for (std::size_t layer = 0; layer < trace.layers; ++layer) {
    ranks.ids[layer].resize(trace.experts);
    std::iota(ranks.ids[layer].begin(), ranks.ids[layer].end(), 0);
    std::sort(ranks.ids[layer].begin(), ranks.ids[layer].end(), [&](std::size_t a, std::size_t b) {
      if (ranks.frequency[layer][a] != ranks.frequency[layer][b]) {
        return ranks.frequency[layer][a] > ranks.frequency[layer][b];
      }
      return a < b;
    });
  }
  return ranks;
}

void assign_hot_experts(Allocation& allocation, const LayerRanks& ranks) {
  allocation.hot_experts.assign(allocation.k_hot.size(), {});
  for (std::size_t layer = 0; layer < allocation.k_hot.size(); ++layer) {
    const std::size_t count = std::min(allocation.k_hot[layer], ranks.ids[layer].size());
    allocation.hot_experts[layer].assign(ranks.ids[layer].begin(), ranks.ids[layer].begin() + count);
  }
}

void validate_optimizer_inputs(const Trace& trace, const SimulatorConfig& config,
                              std::uint64_t budget_bytes) {
  validate_dimensions(trace, config);
  if (config.layers == 0 || config.experts == 0 || config.min_dyn_vram > config.experts ||
      config.bytes_hot == 0 || config.bytes_cold == 0 ||
      config.latency.hot_ms < 0.0 || config.latency.lru_ms < 0.0 || config.latency.ram_ms < 0.0 ||
      config.latency.t25_ms < 0.0 || config.latency.nvme_ms < 0.0) {
    throw std::invalid_argument("invalid optimizer configuration");
  }
  const std::uint64_t minimum = static_cast<std::uint64_t>(config.layers) * config.min_dyn_vram *
                                config.bytes_cold;
  if (budget_bytes < minimum) throw std::invalid_argument("VRAM budget cannot satisfy min_dyn_vram");
}

}  // namespace

Allocation optimize_non_uniform(const Trace& trace, const SimulatorConfig& config,
                                std::uint64_t budget_bytes) {
  validate_optimizer_inputs(trace, config, budget_bytes);
  const LayerRanks ranks = rank_layers(trace);
  Allocation result;
  result.bytes_hot = config.bytes_hot;
  result.bytes_cold = config.bytes_cold;
  result.k_hot.assign(config.layers, 0);
  result.k_lru.assign(config.layers, config.min_dyn_vram);
  std::uint64_t used = static_cast<std::uint64_t>(config.layers) * config.min_dyn_vram * result.bytes_cold;
  if (used > budget_bytes) throw std::invalid_argument("VRAM budget cannot satisfy min_dyn_vram");

  const std::uint64_t hot_bytes = result.bytes_hot;
  const std::uint64_t cold_bytes = result.bytes_cold;
  while (true) {
    double best_score = 0.0;
    std::size_t best_layer = config.layers;
    bool best_hot = false;
    for (std::size_t layer = 0; layer < config.layers; ++layer) {
      const std::size_t h = result.k_hot[layer];
      const std::size_t d = result.k_lru[layer];
      if (h + d >= config.experts) continue;
      if (h < config.experts && used + hot_bytes <= budget_bytes) {
        // High-precision coverage is the primary objective. The larger multiplier makes
        // marginal hot slots win against a cold slot unless their observed frequency is
        // materially lower, which is what creates a non-uniform split on skewed layers.
        const double gain = static_cast<double>(ranks.frequency[layer][ranks.ids[layer][h]]) * 20.0;
        const double score = gain / static_cast<double>(hot_bytes);
        if (score > best_score) {
          best_score = score;
          best_layer = layer;
          best_hot = true;
        }
      }
      if (d < config.experts && used + cold_bytes <= budget_bytes) {
        const double gain = static_cast<double>(ranks.frequency[layer][ranks.ids[layer][h + d]]);
        const double score = gain / static_cast<double>(cold_bytes);
        if (score > best_score) {
          best_score = score;
          best_layer = layer;
          best_hot = false;
        }
      }
    }
    if (best_layer == config.layers || best_score <= 0.0) break;
    if (best_hot) {
      ++result.k_hot[best_layer];
      used += hot_bytes;
    } else {
      ++result.k_lru[best_layer];
      used += cold_bytes;
    }
  }
  assign_hot_experts(result, ranks);
  return result;
}

Allocation uniform_split(const Trace& trace, const SimulatorConfig& config,
                         std::uint64_t budget_bytes) {
  validate_optimizer_inputs(trace, config, budget_bytes);
  const LayerRanks ranks = rank_layers(trace);
  Allocation result;
  result.bytes_hot = config.bytes_hot;
  result.bytes_cold = config.bytes_cold;
  result.k_hot.assign(config.layers, 0);
  result.k_lru.assign(config.layers, config.min_dyn_vram);
  std::uint64_t used = static_cast<std::uint64_t>(config.layers) * config.min_dyn_vram * result.bytes_cold;
  bool progress = true;
  while (progress) {
    progress = false;
    for (std::size_t layer = 0; layer < config.layers; ++layer) {
      if (result.k_hot[layer] + result.k_lru[layer] >= config.experts) continue;
      if (used + result.bytes_hot <= budget_bytes) {
        ++result.k_hot[layer];
        used += result.bytes_hot;
        progress = true;
      }
    }
    for (std::size_t layer = 0; layer < config.layers && used + result.bytes_cold <= budget_bytes; ++layer) {
      if (result.k_hot[layer] + result.k_lru[layer] < config.experts) {
        ++result.k_lru[layer];
        used += result.bytes_cold;
        progress = true;
      }
    }
  }
  assign_hot_experts(result, ranks);
  return result;
}

std::vector<ParetoPoint> make_pareto(const Trace& trace, const SimulatorConfig& config,
                                     const std::vector<std::uint64_t>& budgets) {
  std::vector<ParetoPoint> points;
  points.reserve(budgets.size());
  for (std::uint64_t budget : budgets) {
    Allocation allocation = optimize_non_uniform(trace, config, budget);
    SimulatorConfig run_config = config;
    run_config.total_vram_budget = budget;
    TieredSimulator simulator(run_config, allocation);
    const TierStats stats = simulator.replay(trace);
    points.push_back(ParetoPoint{budget, allocation.vram_bytes(), stats.latency_ms_per_round(),
                                stats.ratio(0), std::move(allocation)});
  }
  return points;
}

void write_pareto_csv(const std::string& path, const std::vector<ParetoPoint>& points) {
  std::ofstream output(path);
  if (!output) throw std::runtime_error("cannot open Pareto CSV output");
  output << "vram_budget_bytes,used_vram_bytes,latency_ms_per_round,high_precision_hit_ratio\n";
  for (const ParetoPoint& point : points) {
    output << point.budget_bytes << ',' << point.used_vram_bytes << ','
           << point.latency_ms_per_round << ',' << point.high_precision_hit_ratio << '\n';
  }
}

}  // namespace hobbit
