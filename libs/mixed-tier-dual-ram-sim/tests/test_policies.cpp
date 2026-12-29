#include "test.hpp"

using namespace dualram;

void exercise(Tier tier, Policy policy) {
    LayerConfig config{};
    if (tier == Tier::FastDynLow) {
        config.dynamic_slots = 2;
        config.dynamic_policy = policy;
    } else if (tier == Tier::HostMid) {
        config.host.mid = 2;
        config.mid_policy = policy;
    } else {
        config.host.low = 2;
        config.low_policy = policy;
    }
    Router router({{1, 6, 1}, 2, 1}, config);
    CHECK(step(router, 1) == Tier::ColdMiss);
    CHECK(step(router, 2) == Tier::ColdMiss);
    CHECK(step(router, 1) == tier);
    CHECK(step(router, 3) == Tier::ColdMiss);
    CHECK(!router.contains({0, 2}, tier));
    CHECK(step(router, 4) == Tier::ColdMiss);
    CHECK(router.contains({0, 1}, tier) == (policy == Policy::SLRU));
    CHECK(router.contains({0, 3}, tier) == (policy == Policy::LRU));
    CHECK(step(router, 4) == tier);
    CHECK(step(router, 5) == Tier::ColdMiss);
    CHECK(!router.contains({0, 1}, tier));
    CHECK(router.contains({0, 4}, tier));
    CHECK(router.contains({0, 5}, tier));
}

int main() {
    for (auto tier : {Tier::FastDynLow, Tier::HostMid, Tier::HostLow}) {
        exercise(tier, Policy::LRU);
        exercise(tier, Policy::SLRU);
    }
    // Demotion of a protected ID puts it at the front of probation.
    const LayerConfig config{0, 0, {4, 1}, Policy::LRU, Policy::SLRU, Policy::SLRU};
    Router router({{1, 8, 1}, 2, 1}, config);
    for (auto id : {0u, 1u, 2u, 3u, 0u, 1u, 0u, 2u, 4u}) step(router, id);
    CHECK(router.contains({0, 3}, Tier::HostLow));
    CHECK(router.contains({0, 1}, Tier::HostMid));
    CHECK(step(router, 5) == Tier::ColdMiss);
    CHECK(router.contains({0, 1}, Tier::HostLow));
    CHECK(step(router, 1) == Tier::HostLow);
    CHECK(!router.contains({0, 1}, Tier::HostMid));
}
