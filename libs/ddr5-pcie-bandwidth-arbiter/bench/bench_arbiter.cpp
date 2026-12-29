#include "ddr5_pcie_bandwidth_arbiter/arbiter.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>

int main() {
  using clock = std::chrono::steady_clock;
  ddr5_pcie::BandwidthArbiter arbiter;
  const ddr5_pcie::LayerObservation observation{12'000'000, 3'000, 76.0};
  constexpr std::uint64_t iterations = 200'000;
  const auto begin = clock::now();
  ddr5_pcie::TuningDecision decision{};
  for (std::uint64_t i = 0; i < iterations; ++i) decision = arbiter.decide(observation);
  const auto end = clock::now();
  const double total_ns =
      static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
  const double ns_per_layer = total_ns / static_cast<double>(iterations);
  std::cout << "ddr5-pcie-bandwidth-arbiter benchmark\n"
            << "iterations=" << iterations << "\n"
            << "ns_per_layer=" << std::fixed << std::setprecision(2) << ns_per_layer << "\n"
            << "reported_decision_ns=" << decision.decision_latency_ns << "\n"
            << "cpu_workers=" << decision.cpu_workers << " dma_streams=" << decision.dma_streams
            << " objective_ms=" << decision.objective_ms << "\n";
  return ns_per_layer < 200.0 ? 0 : 1;
}
