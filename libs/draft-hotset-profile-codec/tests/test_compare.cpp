#include "hsp/hotset_profile.hpp"
#include <cassert>
#include <cmath>
#include <vector>

int main() {
  hsp::HotsetProfile a(1, 4, 100.0, 10);
  hsp::HotsetProfile b(1, 4, 100.0, 10);
  a.update(0, 0, 1.0);
  a.update(0, 1, 1.0);
  b.update(0, 1, 1.0);
  b.update(0, 2, 1.0);
  const std::vector<hsp::ReplayEvent> trace{{0, 2}, {0, 2}, {0, 1}, {0, 3}};
  const auto c = hsp::compare_profiles(a, b, trace, 2);
  assert(std::abs(c.jaccard_overlap[0] - 1.0 / 3.0) < 1e-12);
  assert(c.cosine_similarity[0] > 0.4 && c.cosine_similarity[0] < 0.6);
  assert(std::abs(c.cold_start_hit_rate_lift[0] - 0.5) < 1e-12);
  const auto no_trace = hsp::compare_profiles(a, b, 2);
  assert(no_trace.cold_start_hit_rate_lift[0] == 0.0);
  return 0;
}
