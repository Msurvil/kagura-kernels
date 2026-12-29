#include "tier_cache/tier_cache.hpp"
#include <cassert>

int main() {
  tier_cache::TraceGeneratorConfig config;
  config.decode_operations = 100;
  config.hot_decode_keys = 12;
  config.prefill_span = 30;
  config.prefill_burst = 5;
  config.prefill_period = 20;
  config.seed = 1234;
  const auto first = tier_cache::generate_trace(config);
  const auto second = tier_cache::generate_trace(config);
  assert(first == second);
  assert(first.size() > config.decode_operations);
  bool saw_prefill = false;
  bool saw_decode = false;
  for (const auto& event : first) {
    saw_prefill |= event.phase == tier_cache::Phase::Prefill;
    saw_decode |= event.phase == tier_cache::Phase::Decode;
  }
  assert(saw_prefill && saw_decode);
  return 0;
}
