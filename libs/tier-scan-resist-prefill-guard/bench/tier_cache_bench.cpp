#include "tier_cache/tier_cache.hpp"

#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

int main() {
  tier_cache::TraceGeneratorConfig config;
  config.decode_operations = 50000;
  config.hot_decode_keys = 96;
  config.prefill_span = 8192;
  config.prefill_burst = 512;
  config.prefill_period = 768;
  config.entry_size_bytes = 1;
  const auto trace = tier_cache::generate_trace(config);
  constexpr std::size_t capacity = 256;
  constexpr std::size_t max_entries = 512;

  tier_cache::LruCache lru(capacity, max_entries);
  tier_cache::WTinyLfuCache tiny(capacity, max_entries);
  tier_cache::S3FifoCache s3(capacity, max_entries);
  tier_cache::WTinyLfuCache tiny_guarded_base(capacity, max_entries);
  tier_cache::S3FifoCache s3_guarded_base(capacity, max_entries);
  tier_cache::PhaseAwareGuard guarded_tiny(tiny_guarded_base);
  tier_cache::PhaseAwareGuard guarded_s3(s3_guarded_base);

  std::vector<tier_cache::BenchmarkResult> results;
  results.push_back(tier_cache::benchmark_policy(lru, trace));
  results.push_back(tier_cache::benchmark_policy(tiny, trace));
  results.push_back(tier_cache::benchmark_policy(s3, trace));
  results.push_back(tier_cache::benchmark_policy(guarded_tiny, trace));
  results.push_back(tier_cache::benchmark_policy(guarded_s3, trace));

  std::cout << "trace_events=" << trace.size() << " capacity_bytes=" << capacity << '\n';
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "policy,hit_rate,decode_hit_rate,protected_decode_retention,ops_per_sec,hits,misses,evictions\n";
  for (const auto& result : results) {
    std::cout << result.policy << ',' << result.hit_rate << ',' << result.decode_hit_rate << ','
              << result.protected_decode_retention << ',' << result.operations_per_second << ','
              << result.stats.hits << ',' << result.stats.misses << ',' << result.stats.evictions << '\n';
  }
  return 0;
}
