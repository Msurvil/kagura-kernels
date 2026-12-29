#include "tier_m5/union_prefetch.hpp"

#include <cassert>

int main() {
  using namespace tier_m5;
  TransitionModel model(6, 3);
  const TransitionEntry row0[] = {{1, 0.4F}, {2, 0.3F}, {3, 0.2F}};
  const TransitionEntry row1[] = {{2, 0.8F}, {4, 0.2F}};
  assert(model.set_row(0, PredictionHorizon::one_step, row0));
  assert(model.set_row(1, PredictionHorizon::one_step, row1));
  const RoutingChoice c0[] = {{0, 0.7F}, {1, 0.3F}};
  const RoutingChoice c1[] = {{1, 1.0F}};
  const TokenRouting tokens[] = {c0, c1};
  const ExpertSpec specs[] = {{1, 1.0F}, {1, 1.0F}, {8, 1.0F}, {16, 1.0F}, {4, 1.0F}, {1, 1.0F}};
  UnionPrefetchScheduler scheduler(6, 5);
  const ScheduleResult first = scheduler.schedule(model, tokens, {}, specs, 100);
  const std::vector<PrefetchCandidate> copy(first.ranked_candidates.begin(), first.ranked_candidates.end());
  const ScheduleResult second = scheduler.schedule(model, tokens, {}, specs, 100);
  assert(first.ranked_candidates.size() == second.ranked_candidates.size());
  for (std::size_t i = 0; i < copy.size(); ++i) {
    assert(copy[i].expert_id == second.ranked_candidates[i].expert_id);
    assert(copy[i].union_probability == second.ranked_candidates[i].union_probability);
  }
  return 0;
}
