// MIT License. See the repository LICENSE file.
#include "hobbit_sim.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
  hobbit::TracePattern pattern;
  pattern.layers = 40;
  pattern.experts = 256;
  pattern.top_k = 8;
  pattern.tokens_per_batch = 1;
  pattern.batches = 256;
  pattern.layer_skew.resize(pattern.layers);
  for (std::size_t layer = 0; layer < pattern.layers; ++layer) {
    pattern.layer_skew[layer] = 0.10 + 0.85 * static_cast<double>((layer * 23U) % 29U) / 28.0;
  }
  const hobbit::Trace trace = hobbit::generate_trace(pattern);
  hobbit::SimulatorConfig config;
  config.host_policy = hobbit::HostPolicyKind::WTinyLFU;
  config.t25_capacity = 4096;
  const std::vector<std::uint64_t> budgets{
      12ULL * 1024ULL * 1024ULL * 1024ULL,
      16ULL * 1024ULL * 1024ULL * 1024ULL,
      24ULL * 1024ULL * 1024ULL * 1024ULL};
  std::cout << "vram_budget_bytes,used_vram_bytes,latency_ms_per_round,high_precision_hit_ratio,ns_per_batch\n";
  for (std::uint64_t budget : budgets) {
    hobbit::Allocation allocation = hobbit::optimize_non_uniform(trace, config, budget);
    hobbit::SimulatorConfig run_config = config;
    run_config.total_vram_budget = budget;
    hobbit::TieredSimulator simulator(run_config, allocation);
    constexpr int repeats = 5;  // M=5 replay measurements.
    hobbit::TierStats stats;
    const auto begin = std::chrono::steady_clock::now();
    for (int repeat = 0; repeat < repeats; ++repeat) stats = simulator.replay(trace);
    const auto end = std::chrono::steady_clock::now();
    const double ns_per_batch = static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count()) /
                                static_cast<double>(repeats * trace.batches);
    std::cout << budget << ',' << allocation.vram_bytes() << ',' << std::setprecision(10)
              << stats.latency_ms_per_round() << ',' << stats.ratio(0) << ',' << ns_per_batch << '\n';
  }
  return 0;
}
