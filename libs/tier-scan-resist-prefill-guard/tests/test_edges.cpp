#include "tier_cache/tier_cache.hpp"
#include <cassert>

int main() {
  tier_cache::LruCache lru(0, 4);
  assert(!lru.access(1, 1));
  assert(lru.entry_count() == 0 && lru.size_bytes() == 0);
  tier_cache::WTinyLfuCache tiny(4, 2);
  assert(!tiny.access(1, 5));
  assert(!tiny.access(2, 0));
  tiny.access(1, 2);
  tiny.clear();
  assert(tiny.entry_count() == 0 && tiny.size_bytes() == 0);
  tier_cache::S3FifoCache fifo(4, 2);
  fifo.access(7, 4);
  assert(fifo.size_bytes() <= 4);
  fifo.access(8, 1);
  assert(fifo.size_bytes() <= 4);
  return 0;
}
