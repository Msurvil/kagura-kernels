#include "tier_cache/tier_cache.hpp"
#include <cassert>

int main() {
  tier_cache::LruCache base(4, 8);
  tier_cache::PhaseAwareGuard guard(base, 3);
  guard.access(42, 1, tier_cache::Phase::Decode);
  guard.access(42, 1, tier_cache::Phase::Decode);
  for (std::uint64_t key = 100; key < 120; ++key) guard.access(key, 1, tier_cache::Phase::Prefill);
  assert(guard.contains(42));
  assert(guard.bypassed_prefill() >= 1);
  assert(guard.size_bytes() <= guard.capacity_bytes());
  return 0;
}
