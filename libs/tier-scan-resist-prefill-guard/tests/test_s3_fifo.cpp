#include "tier_cache/tier_cache.hpp"
#include <cassert>

int main() {
  tier_cache::S3FifoCache cache(6, 8, 8);
  for (std::uint64_t key = 1; key <= 4; ++key) cache.access(key, 1);
  cache.access(1, 1);
  cache.access(1, 1);
  for (std::uint64_t key = 10; key < 30; ++key) cache.access(key, 1, tier_cache::Phase::Prefill, 5);
  cache.access(1, 1);
  assert(cache.size_bytes() <= cache.capacity_bytes());
  assert(cache.entry_count() <= 8);
  assert(cache.stats().evictions > 0);
  return 0;
}
