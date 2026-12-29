#include "tier_cache/tier_cache.hpp"
#include <cassert>

int main() {
  tier_cache::LruCache cache(3, 3);
  assert(!cache.access(1, 1));
  assert(!cache.access(2, 1));
  assert(cache.access(1, 1));
  assert(!cache.access(3, 1));
  assert(cache.contains(1));
  assert(!cache.access(4, 1));
  assert(!cache.contains(2));
  assert(cache.contains(1));
  assert(cache.size_bytes() == 3);
  assert(cache.entry_count() == 3);
  assert(cache.stats().hits == 1);
  return 0;
}
