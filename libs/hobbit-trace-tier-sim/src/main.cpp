// MIT License. See the repository LICENSE file.
#include "hobbit_sim.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::uint64_t gibibytes(std::uint64_t value) { return value * 1024ULL * 1024ULL * 1024ULL; }

hobbit::Trace make_demo_trace() {
  hobbit::TracePattern pattern;
  pattern.layers = 40;
  pattern.experts = 256;
  pattern.batches = 64;
  pattern.tokens_per_batch = 1;
  pattern.top_k = 8;
  pattern.layer_skew.resize(pattern.layers);
  for (std::size_t layer = 0; layer < pattern.layers; ++layer) {
    pattern.layer_skew[layer] = 0.15 + 0.80 * static_cast<double>((layer * 11U) % 19U) / 18.0;
  }
  return hobbit::generate_trace(pattern);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string policy_name = argc > 1 ? argv[1] : "lru";
  hobbit::SimulatorConfig config;
  if (policy_name == "arc") config.host_policy = hobbit::HostPolicyKind::ARC;
  else if (policy_name == "wtinylfu" || policy_name == "w-tinylfu") config.host_policy = hobbit::HostPolicyKind::WTinyLFU;
  else if (policy_name != "lru") {
    std::cerr << "usage: hobbit-trace-tier-sim [lru|arc|wtinylfu]\n";
    return EXIT_FAILURE;
  }
  config.t25_capacity = 2048;
  const hobbit::Trace trace = make_demo_trace();
  const hobbit::Allocation allocation = hobbit::optimize_non_uniform(trace, config, config.total_vram_budget);
  hobbit::TieredSimulator simulator(config, allocation);
  const hobbit::TierStats stats = simulator.replay(trace);
  std::cout << "policy," << policy_name << '\n';
  std::cout << "events," << stats.total << '\n';
  std::cout << "hot_ratio," << std::setprecision(10) << stats.ratio(0) << '\n';
  std::cout << "lru_ratio," << stats.ratio(1) << '\n';
  std::cout << "ram_ratio," << stats.ratio(2) << '\n';
  std::cout << "t25_ratio," << stats.ratio(3) << '\n';
  std::cout << "nvme_ratio," << stats.ratio(4) << '\n';
  std::cout << "latency_ms_per_round," << stats.latency_ms_per_round() << '\n';
  return stats.conserved() ? EXIT_SUCCESS : EXIT_FAILURE;
}
