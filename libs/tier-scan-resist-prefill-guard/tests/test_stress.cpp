#include "tier_cache/tier_cache.hpp"
#include <cassert>

template <typename Cache>
void exercise(Cache& cache) {
  for (std::uint64_t i = 0; i < 100000; ++i) {
    const std::size_t bytes = static_cast<std::size_t>((i % 5) + 1);
    const auto phase = (i % 17 == 0) ? tier_cache::Phase::Prefill : tier_cache::Phase::Decode;
    cache.access((i * 37) % 211, bytes, phase, static_cast<std::uint32_t>(i % 8));
    assert(cache.size_bytes() <= cache.capacity_bytes());
    assert(cache.entry_count() <= 64);
  }
  cache.clear();
  assert(cache.size_bytes() == 0);
  assert(cache.entry_count() == 0);
}

int main() {
  tier_cache::LruCache lru(97, 64);
  tier_cache::WTinyLfuCache tiny(97, 64, 128);
  tier_cache::S3FifoCache s3(97, 64, 128);
  exercise(lru);
  exercise(tiny);
  exercise(s3);
  return 0;
}
