#include "hsp/hotset_profile.hpp"
#include <cassert>

int main() {
  hsp::HotsetProfile p(2, 4, 100.0, 10);
  for (int i = 0; i < 5; ++i) p.update(0, 2, 1.0);
  for (int i = 0; i < 3; ++i) p.update(0, 1, 2.0);
  p.update(1, 3, 1.0);
  const auto plan = p.compute_warm_plan(2);
  assert(plan.size() == 2);
  assert(plan[0].size() == 2 && plan[0][0] == 2 && plan[0][1] == 1);
  assert(plan[1].size() == 2 && plan[1][0] == 3 && plan[1][1] == 0);
  return 0;
}
