#include "tier_cache/tier_cache.hpp"
#include <cassert>

int main() {
  tier_cache::WTinyLfuCache cache(8, 16, 64);
  for (int i = 0; i < 8; ++i) {
    assert(!cache.access(7, 1));
    assert(cache.access(7, 1));
  }
  for (std::uint64_t key = 100; key < 180; ++key) cache.access(key, 1, tier_cache::Phase::Prefill, 8);
  assert(cache.contains(7));
  assert(cache.size_bytes() <= cache.capacity_bytes());
  assert(cache.entry_count() <= 16);
  return 0;
}
