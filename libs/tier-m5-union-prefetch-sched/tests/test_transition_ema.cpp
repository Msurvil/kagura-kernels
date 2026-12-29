#include "tier_m5/union_prefetch.hpp"

#include <cassert>
#include <cmath>

int main() {
  using namespace tier_m5;
  TransitionModel model(5, 3, 0.5F);
  const TransitionEntry one0[] = {{1, 1.0F}};
  const TransitionEntry two0[] = {{2, 1.0F}};
  assert(model.set_rows(0, one0, two0));
  const TransitionEntry one1[] = {{2, 1.0F}};
  const TransitionEntry two1[] = {{3, 1.0F}};
  assert(model.update_row_ema(0, one1, two1));
  const auto one = model.row(0, PredictionHorizon::one_step);
  const auto two = model.row(0, PredictionHorizon::two_step);
  assert(one.size() == 2 && two.size() == 2);
  assert(one[0].expert_id == 1 && one[1].expert_id == 2);
  assert(std::fabs(one[0].probability - 0.5F) < 1.0e-6F);
  assert(std::fabs(one[1].probability - 0.5F) < 1.0e-6F);
  assert(two[0].expert_id == 2 && two[1].expert_id == 3);
  assert(std::fabs(two[0].probability - 0.5F) < 1.0e-6F);
  assert(std::fabs(two[1].probability - 0.5F) < 1.0e-6F);
  return 0;
}
