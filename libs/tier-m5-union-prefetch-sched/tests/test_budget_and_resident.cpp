#include "tier_m5/union_prefetch.hpp"

#include <cassert>

int main() {
  using namespace tier_m5;
  TransitionModel model(5, 5);
  const TransitionEntry row[] = {{1, 0.9F}, {2, 0.8F}, {3, 0.7F}, {4, 0.6F}};
  assert(model.set_row(0, PredictionHorizon::one_step, row));
  const RoutingChoice choice[] = {{0, 1.0F}};
  const TokenRouting tokens[] = {choice};
  const std::uint8_t resident[] = {0, 1, 0, 0, 0};
  const ExpertSpec specs[] = {{1, 1.0F}, {100, 1.0F}, {10, 1.0F}, {20, 1.0F}, {30, 1.0F}};
  UnionPrefetchScheduler scheduler(5, 5);
  const ScheduleResult result = scheduler.schedule(model, tokens, resident, specs, 25);
  assert(result.success());
  assert(result.ranked_candidates.size() == 3);
  assert(result.ranked_candidates[0].expert_id == 2);
  assert(result.ranked_candidates[1].expert_id == 3);
  assert(result.ranked_candidates[2].expert_id == 4);
  assert(result.selected.size() == 1);
  assert(result.selected[0].expert_id == 2);
  assert(result.selected_bytes == 10);
  return 0;
}
