#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ddr5_pcie {

inline constexpr double kDefaultDdr5BandwidthGbps = 80.0;
inline constexpr std::uint64_t kDefaultRamHitBytes = 64;
inline constexpr std::uint64_t kDefaultNvmeMissBytes = 4096;
inline constexpr std::uint64_t kDecisionBudgetNs = 200;

struct ArbiterConfig {
  double ddr5_bandwidth_gbps = kDefaultDdr5BandwidthGbps;
  std::uint32_t min_cpu_workers = 1;
  std::uint32_t max_cpu_workers = 3;
  std::uint32_t min_dma_streams = 1;
  std::uint32_t max_dma_streams = 3;
  std::uint64_t ram_hit_bytes = kDefaultRamHitBytes;
  std::uint64_t nvme_miss_bytes = kDefaultNvmeMissBytes;
  double cpu_compute_ms_per_million_hits = 0.20;
  double dma_setup_ms = 0.002;
  double bandwidth_ema_alpha = 0.25;
  double contention_penalty = 0.08;
};

struct LayerObservation {
  std::uint64_t ram_hits = 0;
  std::uint64_t nvme_misses = 0;
  double observed_memory_bandwidth_gbps = 0.0;
  // Optional baseline times at one worker or stream. Zero selects the model.
  double cpu_moe_ms = 0.0;
  double dma_h2d_ms = 0.0;
  // Optional explicit traffic. Zero derives traffic from the hit/miss counts.
  std::uint64_t cpu_bytes = 0;
  std::uint64_t dma_bytes = 0;
};

struct TuningDecision {
  std::uint32_t cpu_workers = 1;
  std::uint32_t dma_streams = 1;
  double cpu_moe_ms = 0.0;
  double dma_h2d_ms = 0.0;
  double objective_ms = 0.0;
  double effective_bandwidth_gbps = kDefaultDdr5BandwidthGbps;
  std::uint64_t decision_latency_ns = 0;
  std::uint64_t sequence = 0;
};

struct Evaluation {
  double cpu_moe_ms = 0.0;
  double dma_h2d_ms = 0.0;
  double objective_ms = 0.0;
  double cpu_bandwidth_gbps = 0.0;
  double dma_bandwidth_gbps = 0.0;
};

class BandwidthArbiter {
 public:
  explicit BandwidthArbiter(ArbiterConfig config = {}) noexcept;

  [[nodiscard]] const ArbiterConfig& config() const noexcept { return config_; }
  [[nodiscard]] double estimated_bandwidth_gbps() const noexcept { return bandwidth_gbps_; }
  [[nodiscard]] std::uint64_t decisions() const noexcept { return sequence_; }

  // Evaluates a fixed worker/stream pair without changing adaptive state.
  [[nodiscard]] Evaluation evaluate(const LayerObservation& observation,
                                    std::uint32_t cpu_workers,
                                    std::uint32_t dma_streams) const noexcept;

  // Updates the bandwidth estimate and selects the pair minimizing max(cpu, dma).
  [[nodiscard]] TuningDecision decide(const LayerObservation& observation) noexcept;

  void reset() noexcept;

 private:
  ArbiterConfig config_{};
  double bandwidth_gbps_ = kDefaultDdr5BandwidthGbps;
  std::uint64_t sequence_ = 0;
};

struct SimulationEvent {
  std::uint64_t layer = 0;
  TuningDecision decision{};
  double start_ms = 0.0;
  double finish_ms = 0.0;
};

struct SimulationResult {
  std::vector<SimulationEvent> events;
  double total_time_ms = 0.0;
  double average_objective_ms = 0.0;
  double max_objective_ms = 0.0;
};

struct SweepPoint {
  std::uint32_t cpu_workers = 1;
  std::uint32_t dma_streams = 1;
  double objective_ms = 0.0;
  double cpu_moe_ms = 0.0;
  double dma_h2d_ms = 0.0;
  bool pareto_optimal = false;
};

class ContentionSimulator {
 public:
  explicit ContentionSimulator(ArbiterConfig config = {}) noexcept
      : config_(config), arbiter_(config) {}

  [[nodiscard]] SimulationResult run(std::span<const LayerObservation> layers);

  [[nodiscard]] std::vector<SweepPoint> sweep(const LayerObservation& observation) const;

  void reset() noexcept;

  [[nodiscard]] BandwidthArbiter& arbiter() noexcept { return arbiter_; }
  [[nodiscard]] const BandwidthArbiter& arbiter() const noexcept { return arbiter_; }

 private:
  ArbiterConfig config_{};
  BandwidthArbiter arbiter_;
};

}  // namespace ddr5_pcie
