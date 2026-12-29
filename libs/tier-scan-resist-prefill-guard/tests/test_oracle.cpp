#include "tier_cache/tier_cache.hpp"
#include <cassert>
#include <vector>

int main() {
  using tier_cache::Phase;
  std::vector<tier_cache::TraceEvent> trace = {
      {Phase::Decode, 1, 1}, {Phase::Decode, 2, 1}, {Phase::Decode, 3, 1},
      {Phase::Decode, 1, 1}, {Phase::Decode, 2, 1}, {Phase::Decode, 3, 1},
      {Phase::Decode, 1, 1}, {Phase::Decode, 2, 1}};
  const auto result = tier_cache::BeladyOracle::evaluate(trace, 2);
  assert(result.accesses == trace.size());
  assert(result.hits == 4);
  assert(result.hit_rate > 0.49 && result.hit_rate < 0.51);
  const std::vector<tier_cache::TraceEvent> variable = {
      {Phase::Decode, 1, 2}, {Phase::Decode, 2, 1}, {Phase::Decode, 3, 2},
      {Phase::Decode, 1, 2}, {Phase::Decode, 2, 1}};
  const auto variable_result = tier_cache::BeladyOracle::evaluate(variable, 3);
  assert(variable_result.hits == 1);
  return 0;
}
