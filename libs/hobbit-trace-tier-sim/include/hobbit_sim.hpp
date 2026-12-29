// MIT License. See the repository LICENSE file.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace hobbit {

enum class HostPolicyKind { LRU, ARC, WTinyLFU };

struct TraceEvent {
  std::uint32_t layer{};
  std::uint32_t expert{};
};

struct Trace {
  std::size_t layers{};
  std::size_t experts{};
  std::size_t batches{};
  std::size_t tokens_per_batch{};
  std::size_t top_k{};
  std::vector<TraceEvent> events;
  std::size_t rounds() const noexcept { return batches; }
};

struct TracePattern {
  std::size_t layers = 40;
  std::size_t experts = 256;
  std::size_t batches = 100;
  std::size_t tokens_per_batch = 1;
  std::size_t top_k = 8;
  std::uint64_t seed = 0x6d6f655f74726163ULL;
  // Values in [0, 1]. Larger values concentrate accesses in fewer experts.
  std::vector<double> layer_skew;
};

Trace generate_trace(const TracePattern& pattern);

struct Allocation {
  std::vector<std::size_t> k_hot;
  std::vector<std::size_t> k_lru;
  std::vector<std::vector<std::size_t>> hot_experts;
  std::size_t bytes_hot = 16U * 1024U * 1024U;
  std::size_t bytes_cold = 4U * 1024U * 1024U;

  std::uint64_t vram_bytes() const noexcept;
  bool valid_for(std::size_t layers, std::size_t min_dyn_vram,
                 std::uint64_t budget) const noexcept;
};

struct LatencyModel {
  double hot_ms = 0.002;
  double lru_ms = 0.004;
  double ram_ms = 0.080;
  double t25_ms = 0.300;
  double nvme_ms = 2.500;
};

struct SimulatorConfig {
  std::size_t layers = 40;
  std::size_t experts = 256;
  std::size_t min_dyn_vram = 22;
  std::size_t host_capacity = 1024;
  std::size_t t25_capacity = 0;
  std::size_t bytes_hot = 16U * 1024U * 1024U;
  std::size_t bytes_cold = 4U * 1024U * 1024U;
  HostPolicyKind host_policy = HostPolicyKind::LRU;
  LatencyModel latency{};
  std::uint64_t total_vram_budget = 12ULL * 1024ULL * 1024ULL * 1024ULL;
};

class LRUCache {
 public:
  LRUCache(std::size_t key_count, std::size_t capacity);
  bool access(std::size_t key) noexcept;
  void reset() noexcept;
  std::size_t capacity() const noexcept { return capacity_; }
  std::size_t size() const noexcept { return used_; }
  const std::vector<std::int32_t>& slot_of() const noexcept { return slot_of_; }

 private:
  std::size_t capacity_{};
  std::size_t used_{};
  std::int32_t head_ = -1;
  std::int32_t tail_ = -1;
  std::vector<std::int32_t> slot_of_;
  std::vector<std::int32_t> prev_;
  std::vector<std::int32_t> next_;
  std::vector<std::uint32_t> slot_key_;
  void unlink(std::int32_t slot) noexcept;
  void link_front(std::int32_t slot) noexcept;
  void move_front(std::int32_t slot) noexcept;
};

class ARCCache {
 public:
  ARCCache(std::size_t key_count, std::size_t capacity);
  bool access(std::size_t key) noexcept;
  void reset() noexcept;
  std::size_t capacity() const noexcept { return capacity_; }
  std::size_t size() const noexcept { return t1_size_ + t2_size_; }
  std::size_t target_p() const noexcept { return p_; }
  const std::vector<std::int32_t>& slot_of() const noexcept { return slot_of_; }

 private:
  enum List : std::uint8_t { T1 = 0, T2 = 1, B1 = 2, B2 = 3, NONE = 4 };
  std::size_t capacity_{};
  std::size_t p_{};
  std::size_t t1_size_{};
  std::size_t t2_size_{};
  std::size_t b1_size_{};
  std::size_t b2_size_{};
  std::vector<std::int32_t> slot_of_;
  std::vector<std::int32_t> prev_;
  std::vector<std::int32_t> next_;
  std::array<std::int32_t, 4> head_{{-1, -1, -1, -1}};
  std::array<std::int32_t, 4> tail_{{-1, -1, -1, -1}};
  std::array<std::size_t, 4> list_size_{{0, 0, 0, 0}};
  std::vector<std::uint8_t> state_;
  void unlink(List list, std::int32_t key) noexcept;
  void link_front(List list, std::int32_t key) noexcept;
  void move_front(List list, std::int32_t key) noexcept;
  void discard_tail(List list) noexcept;
  void replace(std::size_t incoming) noexcept;
  void trim_ghosts() noexcept;
};

class WTinyLFUCache {
 public:
  WTinyLFUCache(std::size_t key_count, std::size_t capacity);
  bool access(std::size_t key) noexcept;
  void reset() noexcept;
  std::size_t capacity() const noexcept { return capacity_; }
  std::size_t size() const noexcept { return size_; }
  std::size_t window_size() const noexcept { return window_size_; }
  std::size_t protected_size() const noexcept { return protected_size_; }
  const std::vector<std::int32_t>& slot_of() const noexcept { return slot_of_; }

 private:
  enum State : std::uint8_t { NONE = 0, WINDOW = 1, PROBATION = 2, PROTECTED = 3 };
  std::size_t key_count_{};
  std::size_t capacity_{};
  std::size_t window_capacity_{};
  std::size_t main_capacity_{};
  std::size_t protected_capacity_{};
  std::size_t size_{};
  std::size_t window_size_{};
  std::size_t probation_size_{};
  std::size_t protected_size_{};
  std::size_t operations_{};
  std::size_t sketch_width_{};
  std::vector<std::int32_t> slot_of_;
  std::vector<std::int32_t> prev_;
  std::vector<std::int32_t> next_;
  std::vector<std::uint8_t> state_;
  std::array<std::int32_t, 3> head_{{-1, -1, -1}};
  std::array<std::int32_t, 3> tail_{{-1, -1, -1}};
  std::vector<std::uint8_t> sketch_;  // Four rows of packed 4-bit counters.
  std::vector<std::uint8_t> doorkeeper_;

  std::uint64_t hash(std::size_t key, std::uint64_t seed) const noexcept;
  std::uint8_t estimate(std::size_t key) const noexcept;
  void record(std::size_t key) noexcept;
  void age() noexcept;
  void unlink(State state, std::int32_t key) noexcept;
  void link_front(State state, std::int32_t key) noexcept;
  void move_front(State state, std::int32_t key) noexcept;
  void admit_to_main(std::int32_t key) noexcept;
  void remove_key(State state, std::int32_t key) noexcept;
};

struct TierStats {
  std::uint64_t total = 0;
  std::array<std::uint64_t, 5> hits{{0, 0, 0, 0, 0}};
  // Indexes are T0 hot, T0 LRU, T1 RAM, T2.5, and T2 NVMe.
  double latency_ms = 0.0;
  std::size_t rounds = 0;

  double latency_ms_per_round() const noexcept;
  double ratio(std::size_t tier) const noexcept;
  bool conserved() const noexcept;
};

class TieredSimulator {
 public:
  TieredSimulator(const SimulatorConfig& config, const Allocation& allocation);
  TierStats replay(const Trace& trace) noexcept;
  void reset() noexcept;
  std::uint64_t vram_bytes() const noexcept { return allocation_.vram_bytes(); }
  const Allocation& allocation() const noexcept { return allocation_; }

 private:
  using HostVariant = std::variant<std::monostate, LRUCache, ARCCache, WTinyLFUCache>;
  SimulatorConfig config_;
  Allocation allocation_;
  std::size_t key_count_{};
  std::vector<std::int32_t> hot_slot_;
  std::vector<std::int32_t> lru_slot_;
  std::vector<std::int32_t> lru_prev_;
  std::vector<std::int32_t> lru_next_;
  std::vector<std::uint32_t> lru_slot_key_;
  std::vector<std::int32_t> lru_head_;
  std::vector<std::int32_t> lru_tail_;
  std::vector<std::size_t> lru_used_;
  std::vector<std::size_t> lru_base_;
  std::vector<std::int32_t> t25_slot_;
  std::vector<std::int32_t> t25_prev_;
  std::vector<std::int32_t> t25_next_;
  std::vector<std::uint32_t> t25_slot_key_;
  std::int32_t t25_head_ = -1;
  std::int32_t t25_tail_ = -1;
  std::size_t t25_used_ = 0;
  HostVariant host_;
  TierStats stats_;

  bool access_lru(std::size_t layer, std::size_t key) noexcept;
  bool access_t25(std::size_t key) noexcept;
  void reset_lru() noexcept;
  void reset_t25() noexcept;
  void unlink_lru(std::size_t layer, std::int32_t slot) noexcept;
  void link_lru_front(std::size_t layer, std::int32_t slot) noexcept;
  void move_lru_front(std::size_t layer, std::int32_t slot) noexcept;
  void unlink_t25(std::int32_t slot) noexcept;
  void link_t25_front(std::int32_t slot) noexcept;
  void move_t25_front(std::int32_t slot) noexcept;
};

struct ParetoPoint {
  std::uint64_t budget_bytes{};
  std::uint64_t used_vram_bytes{};
  double latency_ms_per_round{};
  double high_precision_hit_ratio{};
  Allocation allocation;
};

Allocation optimize_non_uniform(const Trace& trace, const SimulatorConfig& config,
                                std::uint64_t budget_bytes);
Allocation uniform_split(const Trace& trace, const SimulatorConfig& config,
                         std::uint64_t budget_bytes);
std::vector<ParetoPoint> make_pareto(const Trace& trace, const SimulatorConfig& config,
                                     const std::vector<std::uint64_t>& budgets);
void write_pareto_csv(const std::string& path, const std::vector<ParetoPoint>& points);

}  // namespace hobbit
