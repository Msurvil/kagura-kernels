#include "report_engine/tree_cost_model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>

int main() {
  using report_engine::HardwareProfile;
  using report_engine::Topology;
  using report_engine::TopologyOptimizer;

  const double hit_rates[] = {0.0, 0.25, 0.50, 0.75, 1.0};
  const double alphas[] = {0.50, 0.60, 0.70, 0.80, 0.90, 0.95};
  std::printf("tree-cost regime map (C=chain M=5, T=best branching tree)\n");
  std::printf("alpha hit_rate chain_tokens_per_s tree_tokens_per_s winner\n");
  for (double alpha : alphas) {
    for (double hit_rate : hit_rates) {
      HardwareProfile profile;
      profile.draft_alpha = alpha;
      profile.vram_hit_rate = hit_rate;
      profile.vram_capacity_bytes = 256.0 * 1024.0 * 1024.0;
      const double chain_rate =
          Topology::chain(5, alpha).expected_accepted_tokens() /
          report_engine::RoundCostModel::round_time(Topology::chain(5, alpha), profile);
      const auto optimized = TopologyOptimizer{}.optimize(profile);
      double best_tree_rate = -std::numeric_limits<double>::infinity();
      for (const auto& candidate : optimized.candidates) {
        if (!candidate.is_chain) {
          best_tree_rate = std::max(best_tree_rate, candidate.throughput_tokens_per_second);
        }
      }
      const char winner = chain_rate >= best_tree_rate ? 'C' : 'T';
      std::printf("%.2f %.2f %17.3f %17.3f %c\n", alpha, hit_rate, chain_rate,
                  best_tree_rate, winner);
    }
  }

  HardwareProfile timing_profile;
  timing_profile.draft_alpha = 0.80;
  const auto start = std::chrono::steady_clock::now();
  double checksum = 0.0;
  for (int iteration = 0; iteration < 200; ++iteration) {
    checksum += TopologyOptimizer{}.optimize(timing_profile).best.throughput_tokens_per_second;
  }
  const auto stop = std::chrono::steady_clock::now();
  const double elapsed_us =
      std::chrono::duration<double, std::micro>(stop - start).count() / 200.0;
  std::printf("optimizer_mean_us %.3f checksum %.3f\n", elapsed_us, checksum);
  return 0;
}
