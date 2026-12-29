#include "tier_replay/cache.hpp"
#include <cassert>
#include <stdexcept>

using namespace tier_replay;

int main() {
    const Trace zero{{1, 0, 1.0}, {1, 0, 1.0}};
    LRU zero_policy(0);
    const auto zero_result = replay(zero_policy, zero);
    assert(zero_result.metrics.hits == 1);
    assert(zero_policy.used_bytes() == 0);
    bool threw = false;
    try {
        LRU policy(10);
        replay(policy, Trace{{1, 1, 1.0}}, {0.0, 2.0});
    } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    for (std::uint64_t budget : {1ULL, 2ULL, 7ULL, 64ULL}) {
        ARC policy(budget);
        const auto result = replay(policy, Trace{{1, budget, 1.0}, {2, budget / 2 + 1, 1.0}, {1, budget, 1.0}}, {}, true);
        for (const auto used : result.used_bytes_after_step) assert(used <= budget);
    }
    return 0;
}
