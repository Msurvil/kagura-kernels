#include "ddr5_pcie_bandwidth_arbiter/arbiter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace ddr5_pcie {
namespace {

constexpr double kEpsilon = 1.0e-12;

[[nodiscard]] double sanitize_positive(double value, double fallback) noexcept {
  return std::isfinite(value) && value > 0.0 ? value : fallback;
}

[[nodiscard]] std::uint32_t clamp_u32(std::uint32_t value, std::uint32_t low,
                                      std::uint32_t high) noexcept {
  if (low > high) std::swap(low, high);
  return std::clamp(value, low, high);
}

[[nodiscard]] double safe_bytes_per_second(double gbps) noexcept {
  return sanitize_positive(gbps, kDefaultDdr5BandwidthGbps) * 1.0e9;
}

}  // namespace

BandwidthArbiter::BandwidthArbiter(ArbiterConfig config) noexcept : config_(config) {
  config_.ddr5_bandwidth_gbps = sanitize_positive(config_.ddr5_bandwidth_gbps,
                                                  kDefaultDdr5BandwidthGbps);
  config_.min_cpu_workers = std::max<std::uint32_t>(1, config_.min_cpu_workers);
  config_.min_dma_streams = std::max<std::uint32_t>(1, config_.min_dma_streams);
  config_.max_cpu_workers = std::max(config_.min_cpu_workers, config_.max_cpu_workers);
  config_.max_dma_streams = std::max(config_.min_dma_streams, config_.max_dma_streams);
  config_.ram_hit_bytes = std::max<std::uint64_t>(1, config_.ram_hit_bytes);
  config_.nvme_miss_bytes = std::max<std::uint64_t>(1, config_.nvme_miss_bytes);
  config_.cpu_compute_ms_per_million_hits =
      sanitize_positive(config_.cpu_compute_ms_per_million_hits, 0.20);
  config_.dma_setup_ms = std::isfinite(config_.dma_setup_ms) && config_.dma_setup_ms >= 0.0
                             ? config_.dma_setup_ms
                             : 0.0;
  config_.bandwidth_ema_alpha = std::clamp(
      std::isfinite(config_.bandwidth_ema_alpha) ? config_.bandwidth_ema_alpha : 0.25,
      0.0, 1.0);
  config_.contention_penalty = std::clamp(
      std::isfinite(config_.contention_penalty) ? config_.contention_penalty : 0.08,
      0.0, 1.0);
  bandwidth_gbps_ = config_.ddr5_bandwidth_gbps;
}

Evaluation BandwidthArbiter::evaluate(const LayerObservation& observation,
                                      std::uint32_t cpu_workers,
                                      std::uint32_t dma_streams) const noexcept {
  cpu_workers = clamp_u32(cpu_workers, config_.min_cpu_workers, config_.max_cpu_workers);
  dma_streams = clamp_u32(dma_streams, config_.min_dma_streams, config_.max_dma_streams);

  const double cpu_bytes = observation.cpu_bytes != 0
                               ? static_cast<double>(observation.cpu_bytes)
                               : static_cast<double>(observation.ram_hits) *
                                     static_cast<double>(config_.ram_hit_bytes);
  const double dma_bytes = observation.dma_bytes != 0
                               ? static_cast<double>(observation.dma_bytes)
                               : static_cast<double>(observation.nvme_misses) *
                                     static_cast<double>(config_.nvme_miss_bytes);
  const double hits_millions = static_cast<double>(observation.ram_hits) / 1.0e6;
  const double base_cpu_ms = observation.cpu_moe_ms > 0.0 &&
                                     std::isfinite(observation.cpu_moe_ms)
                                 ? observation.cpu_moe_ms
                                 : hits_millions * config_.cpu_compute_ms_per_million_hits;
  const double bus_gbps = sanitize_positive(bandwidth_gbps_, config_.ddr5_bandwidth_gbps);

  // Worker and stream demand determine each side's share. The small penalty models
  // arbitration overhead when both clients issue many outstanding requests.
  const double cpu_demand = static_cast<double>(cpu_workers);
  const double dma_demand = static_cast<double>(dma_streams);
  const double total_demand = cpu_demand + dma_demand;
  const double cpu_share = cpu_demand / total_demand;
  const double dma_share = dma_demand / total_demand;
  const double active_clients = static_cast<double>(cpu_workers) +
                                static_cast<double>(dma_streams);
  const double configured_clients = static_cast<double>(config_.max_cpu_workers) +
                                    static_cast<double>(config_.max_dma_streams);
  const double penalty = 1.0 + config_.contention_penalty * (active_clients - 2.0) /
                                   std::max(1.0, configured_clients);
  const double cpu_bw = bus_gbps * cpu_share / penalty;
  const double dma_bw = bus_gbps * dma_share / penalty;
  const double cpu_memory_ms = cpu_bytes <= 0.0 || cpu_bw <= 0.0
                                   ? 0.0
                                   : cpu_bytes / safe_bytes_per_second(cpu_bw) * 1.0e3;
  const double dma_transfer_ms = dma_bytes <= 0.0 || dma_bw <= 0.0
                                     ? 0.0
                                     : dma_bytes / safe_bytes_per_second(dma_bw) * 1.0e3;
  const double cpu_ms = std::max(base_cpu_ms / static_cast<double>(cpu_workers), cpu_memory_ms);
  const double dma_ms = std::max(observation.dma_h2d_ms > 0.0 &&
                                     std::isfinite(observation.dma_h2d_ms)
                                         ? observation.dma_h2d_ms /
                                               static_cast<double>(dma_streams)
                                         : 0.0,
                                 dma_transfer_ms) +
                        (dma_bytes > 0.0 ? config_.dma_setup_ms : 0.0);
  return Evaluation{cpu_ms, dma_ms, std::max(cpu_ms, dma_ms), cpu_bw, dma_bw};
}

TuningDecision BandwidthArbiter::decide(const LayerObservation& observation) noexcept {
  const auto begin = std::chrono::steady_clock::now();
  const double observed = observation.observed_memory_bandwidth_gbps;
  if (std::isfinite(observed) && observed > 0.0) {
    bandwidth_gbps_ = config_.bandwidth_ema_alpha * observed +
                      (1.0 - config_.bandwidth_ema_alpha) * bandwidth_gbps_;
    bandwidth_gbps_ = std::clamp(bandwidth_gbps_, 0.25 * config_.ddr5_bandwidth_gbps,
                                 1.25 * config_.ddr5_bandwidth_gbps);
  }

  double best_objective = std::numeric_limits<double>::infinity();
  Evaluation best{};
  std::uint32_t best_workers = config_.min_cpu_workers;
  std::uint32_t best_streams = config_.min_dma_streams;
  for (std::uint32_t workers = config_.min_cpu_workers;; ++workers) {
    for (std::uint32_t streams = config_.min_dma_streams;; ++streams) {
      const Evaluation candidate = evaluate(observation, workers, streams);
      // Stable lexicographic tie-breaking favors more CPU workers first, then fewer streams.
      if (candidate.objective_ms + kEpsilon < best_objective ||
          (std::abs(candidate.objective_ms - best_objective) <= kEpsilon &&
           (workers > best_workers ||
            (workers == best_workers && streams < best_streams)))) {
        best_objective = candidate.objective_ms;
        best = candidate;
        best_workers = workers;
        best_streams = streams;
      }
      if (streams == config_.max_dma_streams) break;
    }
    if (workers == config_.max_cpu_workers) break;
  }

  ++sequence_;
  const auto end = std::chrono::steady_clock::now();
  const auto elapsed =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  return TuningDecision{best_workers,
                        best_streams,
                        best.cpu_moe_ms,
                        best.dma_h2d_ms,
                        best.objective_ms,
                        bandwidth_gbps_,
                        static_cast<std::uint64_t>(std::max<std::int64_t>(1, elapsed)),
                        sequence_};
}

void BandwidthArbiter::reset() noexcept {
  bandwidth_gbps_ = config_.ddr5_bandwidth_gbps;
  sequence_ = 0;
}

SimulationResult ContentionSimulator::run(std::span<const LayerObservation> layers) {
  SimulationResult result;
  result.events.reserve(layers.size());
  double now_ms = 0.0;
  double sum_objective = 0.0;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const TuningDecision decision = arbiter_.decide(layers[i]);
    const double start = now_ms;
    now_ms += decision.objective_ms;
    result.events.push_back(SimulationEvent{static_cast<std::uint64_t>(i), decision, start,
                                            now_ms});
    sum_objective += decision.objective_ms;
    result.max_objective_ms = std::max(result.max_objective_ms, decision.objective_ms);
  }
  result.total_time_ms = now_ms;
  result.average_objective_ms = layers.empty() ? 0.0 : sum_objective / layers.size();
  return result;
}

std::vector<SweepPoint> ContentionSimulator::sweep(const LayerObservation& observation) const {
  std::vector<SweepPoint> points;
  const std::uint64_t worker_count =
      static_cast<std::uint64_t>(config_.max_cpu_workers) - config_.min_cpu_workers + 1U;
  const std::uint64_t stream_count =
      static_cast<std::uint64_t>(config_.max_dma_streams) - config_.min_dma_streams + 1U;
  if (worker_count <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) /
                         std::max<std::uint64_t>(1, stream_count)) {
    points.reserve(static_cast<std::size_t>(worker_count * stream_count));
  }
  for (std::uint32_t workers = config_.min_cpu_workers;; ++workers) {
    for (std::uint32_t streams = config_.min_dma_streams;; ++streams) {
      BandwidthArbiter probe(config_);
      const Evaluation e = probe.evaluate(observation, workers, streams);
      points.push_back(SweepPoint{workers, streams, e.objective_ms, e.cpu_moe_ms,
                                  e.dma_h2d_ms, false});
      if (streams == config_.max_dma_streams) break;
    }
    if (workers == config_.max_cpu_workers) break;
  }
  for (auto& point : points) {
    point.pareto_optimal = true;
    for (const auto& other : points) {
      const bool dominates = other.cpu_moe_ms <= point.cpu_moe_ms + kEpsilon &&
                             other.dma_h2d_ms <= point.dma_h2d_ms + kEpsilon &&
                             (other.cpu_moe_ms + kEpsilon < point.cpu_moe_ms ||
                              other.dma_h2d_ms + kEpsilon < point.dma_h2d_ms);
      if (dominates) {
        point.pareto_optimal = false;
        break;
      }
    }
  }
  return points;
}

void ContentionSimulator::reset() noexcept { arbiter_.reset(); }

}  // namespace ddr5_pcie
