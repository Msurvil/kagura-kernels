#include "tier_m5/union_prefetch.hpp"

#include <cassert>

int main() {
  using namespace tier_m5;
  TransitionModel model(2, 1);
  const TransitionEntry row[] = {{1, 1.0F}};
  assert(model.set_row(0, PredictionHorizon::one_step, row));
  const RoutingChoice choice[] = {{0, 1.0F}};
  const TokenRouting eight[] = {choice, choice, choice, choice,
                                choice, choice, choice, choice};
  const TokenRouting nine[] = {choice, choice, choice, choice, choice,
                               choice, choice, choice, choice};
  const ExpertSpec specs[] = {{1, 1.0F}, {1, 1.0F}};
  UnionPrefetchScheduler scheduler(2, 8);
  assert(scheduler.schedule(model, eight, {}, specs, 1).success());
  assert(scheduler.schedule(model, nine, {}, specs, 1).status ==
         ScheduleStatus::capacity_exceeded);
  assert(scheduler.schedule(model, {}, {}, specs, 1).status ==
         ScheduleStatus::invalid_request);
  return 0;
}
