#include "tier_m5/union_prefetch.hpp"

#include <cassert>
#include <cmath>

int main() {
  using namespace tier_m5;
  const ExpertSpec specs[] = {{10, 1.0F}, {20, 1.0F}, {30, 1.0F}, {40, 1.0F}};
  const std::uint32_t prefetched[] = {1, 2, 3};
  const std::uint32_t actual[] = {2, 3};
  const EvaluationMetrics metrics = evaluate_prefetch(prefetched, actual, specs);
  assert(metrics.hits == 2);
  assert(std::fabs(metrics.hit_rate - 1.0) < 1.0e-12);
  assert(std::fabs(metrics.precision - (2.0 / 3.0)) < 1.0e-12);
  assert(metrics.prefetched_bytes == 90);
  assert(metrics.wasted_bytes == 20);
  assert(std::fabs(metrics.wasted_bytes_ratio - (20.0 / 90.0)) < 1.0e-12);
  return 0;
}
