#include "ddr5_pcie_bandwidth_arbiter/arbiter.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <string_view>
#include <vector>

namespace {
std::atomic<std::size_t> g_allocations{0};

void require_condition(bool condition, const char* expression) {
  if (!condition) {
    std::cerr << "requirement failed: " << expression << "\n";
    std::abort();
  }
}
#define REQUIRE(expr) require_condition(static_cast<bool>(expr), #expr)
}

void* operator new(std::size_t size) {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* ptr = std::malloc(size == 0 ? 1 : size)) return ptr;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* ptr = std::malloc(size == 0 ? 1 : size)) return ptr;
  throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

namespace {
using ddr5_pcie::ArbiterConfig;
using ddr5_pcie::BandwidthArbiter;
using ddr5_pcie::ContentionSimulator;
using ddr5_pcie::LayerObservation;

LayerObservation sample() {
  return LayerObservation{12'000'000, 3'000, 76.0, 0.0, 0.0, 0, 0};
}

void basic_determinism() {
  BandwidthArbiter a;
  BandwidthArbiter b;
  const auto x = a.decide(sample());
  const auto y = b.decide(sample());
  REQUIRE(x.cpu_workers == y.cpu_workers);
  REQUIRE(x.dma_streams == y.dma_streams);
  REQUIRE(x.cpu_moe_ms == y.cpu_moe_ms);
  REQUIRE(x.dma_h2d_ms == y.dma_h2d_ms);
  REQUIRE(x.sequence == 1 && y.sequence == 1);
}

void edge_zero_work() {
  BandwidthArbiter arbiter;
  const auto d = arbiter.decide(LayerObservation{});
  REQUIRE(d.cpu_workers >= 1 && d.dma_streams >= 1);
  REQUIRE(d.objective_ms >= 0.0);
  REQUIRE(std::isfinite(d.objective_ms));
}

void budget_bounds() {
  ArbiterConfig cfg;
  cfg.min_cpu_workers = 2;
  cfg.max_cpu_workers = 3;
  cfg.min_dma_streams = 2;
  cfg.max_dma_streams = 4;
  BandwidthArbiter arbiter(cfg);
  const auto d = arbiter.decide(sample());
  REQUIRE(d.cpu_workers >= 2 && d.cpu_workers <= 3);
  REQUIRE(d.dma_streams >= 2 && d.dma_streams <= 4);
}

void adaptive_bandwidth() {
  BandwidthArbiter arbiter;
  const auto initial = arbiter.estimated_bandwidth_gbps();
  (void)arbiter.decide(LayerObservation{1, 1, 40.0});
  const auto updated = arbiter.estimated_bandwidth_gbps();
  REQUIRE(updated < initial);
  (void)arbiter.decide(LayerObservation{1, 1, 200.0});
  REQUIRE(arbiter.estimated_bandwidth_gbps() > updated);
  REQUIRE(arbiter.estimated_bandwidth_gbps() <= 100.0);
}

void simulator_events() {
  ContentionSimulator simulator;
  const std::vector<LayerObservation> layers{sample(), LayerObservation{100, 2, 70.0}};
  const auto result = simulator.run(layers);
  REQUIRE(result.events.size() == layers.size());
  REQUIRE(result.events[0].start_ms == 0.0);
  REQUIRE(result.events[1].start_ms == result.events[0].finish_ms);
  REQUIRE(result.total_time_ms >= result.average_objective_ms);
}

void pareto_sweep() {
  ArbiterConfig cfg;
  cfg.max_cpu_workers = 4;
  cfg.max_dma_streams = 4;
  ContentionSimulator simulator(cfg);
  const auto points = simulator.sweep(sample());
  REQUIRE(points.size() == 16);
  std::size_t pareto_count = 0;
  for (const auto& point : points) {
    REQUIRE(point.objective_ms >= point.cpu_moe_ms);
    REQUIRE(point.objective_ms >= point.dma_h2d_ms);
    pareto_count += point.pareto_optimal ? 1U : 0U;
  }
  REQUIRE(pareto_count > 0);
}

void latency() {
  ArbiterConfig cfg;
  cfg.max_cpu_workers = 2;
  cfg.max_dma_streams = 2;
  BandwidthArbiter arbiter(cfg);
  const auto d = arbiter.decide(sample());
  REQUIRE(d.decision_latency_ns > 0);
  REQUIRE(d.decision_latency_ns < 1'000'000);
}

void zero_alloc() {
  ArbiterConfig cfg;
  cfg.max_cpu_workers = 4;
  cfg.max_dma_streams = 4;
  BandwidthArbiter arbiter(cfg);
  (void)arbiter.decide(sample());
  g_allocations.store(0, std::memory_order_relaxed);
  for (int i = 0; i < 1000; ++i) {
    (void)arbiter.decide(sample());
  }
  REQUIRE(g_allocations.load(std::memory_order_relaxed) == 0);
}

void reset_behavior() {
  BandwidthArbiter arbiter;
  (void)arbiter.decide(LayerObservation{1, 1, 40.0});
  arbiter.reset();
  REQUIRE(arbiter.decisions() == 0);
  REQUIRE(arbiter.estimated_bandwidth_gbps() == arbiter.config().ddr5_bandwidth_gbps);
}

void nan_inputs() {
  ArbiterConfig cfg;
  cfg.ddr5_bandwidth_gbps = std::numeric_limits<double>::quiet_NaN();
  cfg.bandwidth_ema_alpha = std::numeric_limits<double>::infinity();
  cfg.contention_penalty = -1.0;
  BandwidthArbiter arbiter(cfg);
  const auto before = arbiter.estimated_bandwidth_gbps();
  const auto decision = arbiter.decide(
      LayerObservation{1, 1, std::numeric_limits<double>::quiet_NaN()});
  REQUIRE(std::isfinite(before));
  REQUIRE(std::isfinite(decision.objective_ms));
  REQUIRE(arbiter.estimated_bandwidth_gbps() == before);
}

void explicit_overrides() {
  BandwidthArbiter arbiter;
  const LayerObservation observation{
      .ram_hits = 0,
      .nvme_misses = 0,
      .observed_memory_bandwidth_gbps = 80.0,
      .cpu_moe_ms = 4.0,
      .dma_h2d_ms = 3.0,
      .cpu_bytes = 1'000'000,
      .dma_bytes = 2'000'000};
  const auto decision = arbiter.decide(observation);
  REQUIRE(decision.cpu_moe_ms > 0.0);
  REQUIRE(decision.dma_h2d_ms > 0.0);
  REQUIRE(decision.objective_ms == std::max(decision.cpu_moe_ms, decision.dma_h2d_ms));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string_view test(argv[1]);
  if (test == "basic_determinism") basic_determinism();
  else if (test == "edge_zero_work") edge_zero_work();
  else if (test == "budget_bounds") budget_bounds();
  else if (test == "adaptive_bandwidth") adaptive_bandwidth();
  else if (test == "simulator_events") simulator_events();
  else if (test == "pareto_sweep") pareto_sweep();
  else if (test == "latency") latency();
  else if (test == "zero_alloc") zero_alloc();
  else if (test == "reset_behavior") reset_behavior();
  else if (test == "nan_inputs") nan_inputs();
  else if (test == "explicit_overrides") explicit_overrides();
  else return 3;
  std::cout << test << " passed\n";
  return 0;
}
