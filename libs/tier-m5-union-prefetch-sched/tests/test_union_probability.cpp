#include "tier_m5/union_prefetch.hpp"

#include <cassert>
#include <cmath>

int main() {
  using namespace tier_m5;
  TransitionModel model(4, 4);
  const TransitionEntry row0[] = {{2, 0.4F}, {3, 0.6F}};
  assert(model.set_row(0, PredictionHorizon::one_step, row0));
  const RoutingChoice choice0[] = {{0, 1.0F}};
  const RoutingChoice choice1[] = {{0, 1.0F}};
  const TokenRouting tokens[] = {choice0, choice1};
  const ExpertSpec specs[] = {{1, 1.0F}, {1, 1.0F}, {10, 1.0F}, {10, 1.0F}};
  UnionPrefetchScheduler scheduler(4, 5);
  const ScheduleResult result = scheduler.schedule(model, tokens, {}, specs, 100);
  assert(result.success());
  assert(result.ranked_candidates.size() == 2);
  assert(result.ranked_candidates[0].expert_id == 3);
  assert(result.ranked_candidates[1].expert_id == 2);
  assert(std::fabs(result.ranked_candidates[0].union_probability - 0.84F) < 1.0e-6F);
  assert(std::fabs(result.ranked_candidates[1].union_probability - 0.64F) < 1.0e-6F);
  return 0;
}
