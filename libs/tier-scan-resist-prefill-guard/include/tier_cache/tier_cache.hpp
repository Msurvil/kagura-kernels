#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tier_cache {

enum class Phase : std::uint8_t { Prefill, Decode };

struct CacheStats {
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t admissions = 0;
  std::uint64_t evictions = 0;
  std::uint64_t rejected = 0;
};

class TierCachePolicy {
 public:
  virtual ~TierCachePolicy() = default;
  virtual bool access(std::uint64_t key, std::size_t size_bytes,
                      Phase phase = Phase::Decode,
                      std::uint32_t prefill_burst = 0) = 0;
  virtual bool contains(std::uint64_t key) const = 0;
  virtual void clear() = 0;
  virtual std::size_t size_bytes() const = 0;
  virtual std::size_t capacity_bytes() const = 0;
  virtual std::size_t entry_count() const = 0;
  virtual CacheStats stats() const = 0;
  virtual std::string_view name() const = 0;
};

class LruCache final : public TierCachePolicy {
 public:
  LruCache(std::size_t capacity_bytes, std::size_t max_entries);
  ~LruCache() override;
  bool access(std::uint64_t key, std::size_t size_bytes,
              Phase phase = Phase::Decode,
              std::uint32_t prefill_burst = 0) override;
  bool contains(std::uint64_t key) const override;
  void clear() override;
  std::size_t size_bytes() const override;
  std::size_t capacity_bytes() const override;
  std::size_t entry_count() const override;
  CacheStats stats() const override;
  std::string_view name() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class WTinyLfuCache final : public TierCachePolicy {
 public:
  WTinyLfuCache(std::size_t capacity_bytes, std::size_t max_entries,
                std::size_t sketch_width = 2048);
  ~WTinyLfuCache() override;
  bool access(std::uint64_t key, std::size_t size_bytes,
              Phase phase = Phase::Decode,
              std::uint32_t prefill_burst = 0) override;
  bool contains(std::uint64_t key) const override;
  void clear() override;
  std::size_t size_bytes() const override;
  std::size_t capacity_bytes() const override;
  std::size_t entry_count() const override;
  CacheStats stats() const override;
  std::string_view name() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class S3FifoCache final : public TierCachePolicy {
 public:
  S3FifoCache(std::size_t capacity_bytes, std::size_t max_entries,
              std::size_t ghost_entries = 0);
  ~S3FifoCache() override;
  bool access(std::uint64_t key, std::size_t size_bytes,
              Phase phase = Phase::Decode,
              std::uint32_t prefill_burst = 0) override;
  bool contains(std::uint64_t key) const override;
  void clear() override;
  std::size_t size_bytes() const override;
  std::size_t capacity_bytes() const override;
  std::size_t entry_count() const override;
  CacheStats stats() const override;
  std::string_view name() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class PhaseAwareGuard final : public TierCachePolicy {
 public:
  PhaseAwareGuard(TierCachePolicy& policy, std::uint32_t burst_threshold = 3);
  bool access(std::uint64_t key, std::size_t size_bytes,
              Phase phase = Phase::Decode,
              std::uint32_t prefill_burst = 0) override;
  bool contains(std::uint64_t key) const override;
  void clear() override;
  std::size_t size_bytes() const override;
  std::size_t capacity_bytes() const override;
  std::size_t entry_count() const override;
  CacheStats stats() const override;
  std::string_view name() const override;
  std::uint64_t bypassed_prefill() const;

 private:
  TierCachePolicy* policy_;
  std::uint32_t threshold_;
  std::uint32_t prefill_run_ = 0;
  std::uint64_t bypassed_ = 0;
  std::string label_;
};

struct TraceEvent {
  Phase phase = Phase::Decode;
  std::uint64_t key = 0;
  std::size_t size_bytes = 1;
  bool operator==(const TraceEvent&) const = default;
};

struct TraceGeneratorConfig {
  std::size_t decode_operations = 20000;
  std::size_t hot_decode_keys = 128;
  std::size_t prefill_span = 4096;
  std::size_t prefill_burst = 128;
  std::size_t prefill_period = 512;
  double zipf_alpha = 1.15;
  std::size_t entry_size_bytes = 1;
  std::uint64_t seed = 0x9e3779b97f4a7c15ULL;
};

std::vector<TraceEvent> generate_trace(const TraceGeneratorConfig& config);

struct OracleResult {
  std::uint64_t hits = 0;
  std::uint64_t accesses = 0;
  double hit_rate = 0.0;
};

class BeladyOracle {
 public:
  static OracleResult evaluate(const std::vector<TraceEvent>& trace,
                               std::size_t capacity_bytes);
};

struct BenchmarkResult {
  std::string_view policy;
  double hit_rate = 0.0;
  double decode_hit_rate = 0.0;
  double protected_decode_retention = 0.0;
  double operations_per_second = 0.0;
  CacheStats stats{};
};

BenchmarkResult benchmark_policy(TierCachePolicy& policy,
                                 const std::vector<TraceEvent>& trace);

}  // namespace tier_cache
