#include "tier_replay/cache.hpp"
#include <cassert>
#include <cmath>

using namespace tier_replay;

int main() {
    const Trace trace{{1, 4, 1.0}, {2, 6, 1.0}, {2, 6, 1.0}};
    LRU policy(10);
    const auto result = replay(policy, trace, {10.0, 2.0});
    assert(result.metrics.requests == 3);
    assert(result.metrics.hits == 1);
    assert(result.metrics.byte_hits == 6);
    assert(result.metrics.requested_bytes == 16);
    assert(result.metrics.fetched_bytes == 10);
    assert(result.metrics.evictions == 0);
    assert(std::abs(result.metrics.hit_rate() - 1.0 / 3.0) < 1e-12);
    assert(std::abs(result.metrics.byte_hit_rate() - 6.0 / 16.0) < 1e-12);
    const double expected = 4.0 / 2e9 + 6.0 / 2e9 + 6.0 / 10e9;
    assert(std::abs(result.metrics.transfer_seconds - expected) < 1e-18);
    return 0;
}
