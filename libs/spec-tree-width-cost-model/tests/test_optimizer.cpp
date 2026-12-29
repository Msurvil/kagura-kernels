#include "report_engine/tree_cost_model.hpp"
#include "test_common.hpp"

#include <algorithm>

int main() {
  using report_engine::HardwareProfile;
  using report_engine::TopologyOptimizer;
  HardwareProfile profile;
  profile.draft_alpha = 0.77;
  const auto result = TopologyOptimizer{}.optimize(profile);
  require_true(result.candidates.size() > 16, "optimizer includes tree candidates in addition to chains");

  bool saw_tree = false;
  bool saw_chain5 = false;
  double maximum = 0.0;
  for (const auto& candidate : result.candidates) {
    require_true(candidate.topology.node_count() <= 16, "candidate obeys node bound");
    require_true(candidate.topology.path_probability_sum() > 0.99, "candidate conserves probability");
    maximum = std::max(maximum, candidate.throughput_tokens_per_second);
    saw_tree = saw_tree || !candidate.is_chain;
    saw_chain5 = saw_chain5 || (candidate.is_chain && candidate.topology.node_count() == 5);
  }
  require_true(saw_tree, "optimizer generated at least one tree");
  require_true(saw_chain5, "optimizer generated the M=5 chain");
  require_near(result.best.throughput_tokens_per_second, maximum, 1.0e-9,
               "optimizer returns the highest-throughput candidate");
  return 0;
}
