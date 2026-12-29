#include "report_engine/tree_cost_model.hpp"
#include "test_common.hpp"

#include <cmath>

int main() {
  using report_engine::HardwareProfile;
  using report_engine::RoundCostModel;
  using report_engine::Topology;

  HardwareProfile profile;
  require_true(RoundCostModel::expected_unique_experts(1, profile) >= 1.0 - 1.0e-12,
               "one draw loads one expected expert");
  const double unique4 = RoundCostModel::expected_unique_experts(4, profile);
  const double unique12 = RoundCostModel::expected_unique_experts(12, profile);
  require_true(unique12 >= unique4, "coupon collector union grows monotonically");
  require_true(unique12 <= static_cast<double>(profile.expert_count),
               "expert union is bounded by expert count");

  const Topology small = Topology::chain(5, profile.draft_alpha);
  const Topology large = Topology::chain(12, profile.draft_alpha);
  const double small_time = RoundCostModel::round_time(small, profile);
  const double large_time = RoundCostModel::round_time(large, profile);
  require_true(std::isfinite(small_time) && small_time > 0.0, "round time is finite and positive");
  require_true(large_time > small_time, "round time grows with verified nodes");

  HardwareProfile hot = profile;
  hot.vram_hit_rate = 1.0;
  HardwareProfile cold = profile;
  cold.vram_hit_rate = 0.0;
  require_true(RoundCostModel::round_time(small, cold) >
                   RoundCostModel::round_time(small, hot),
               "NVMe miss penalty responds to VRAM hit rate");

  HardwareProfile tight = profile;
  tight.vram_capacity_bytes = 32.0 * 1024.0 * 1024.0;
  const double tight_time = RoundCostModel::round_time(large, tight);
  require_true(tight_time > large_time, "tight VRAM adds micro-wave split penalty");
  return 0;
}
