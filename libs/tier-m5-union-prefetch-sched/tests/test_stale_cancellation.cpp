#include "tier_m5/union_prefetch.hpp"

#include <cassert>

int main() {
  using namespace tier_m5;
  TransitionModel model(4, 2);
  const TransitionEntry row0[] = {{1, 1.0F}};
  const TransitionEntry row1[] = {{2, 1.0F}};
  const TransitionEntry row2[] = {{3, 1.0F}};
  assert(model.set_row(0, PredictionHorizon::one_step, row0));
  assert(model.set_row(1, PredictionHorizon::one_step, row1));
  assert(model.set_row(2, PredictionHorizon::one_step, row2));
  const RoutingChoice c0[] = {{0, 1.0F}};
  const RoutingChoice c1[] = {{1, 1.0F}};
  const RoutingChoice c2[] = {{2, 1.0F}};
  const TokenRouting tokens[] = {c0, c1, c2};
  const ExpertSpec specs[] = {{1, 1.0F}, {1, 1.0F}, {1, 1.0F}, {1, 1.0F}};
  UnionPrefetchScheduler scheduler(4, 3);
  const ScheduleResult result = scheduler.schedule(model, tokens, {}, specs, 10);
  assert(result.success() && result.selected.size() == 3);
  assert(scheduler.cancel_stale_prefetch(1) == 2);
  assert(scheduler.selected().size() == 1);
  assert(scheduler.selected()[0].expert_id == 1);
  const auto canceled = scheduler.canceled_experts();
  assert(canceled.size() == 2 && canceled[0] == 2 && canceled[1] == 3);
  return 0;
}
