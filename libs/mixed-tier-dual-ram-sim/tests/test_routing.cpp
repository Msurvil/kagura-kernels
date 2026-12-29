#include "test.hpp"

using namespace dualram;

int main() {
    using enum Tier;
    const Model model{{2, 5, 2}, 10, 4, 18, 14};
    const std::array layouts{LayerConfig{1, 1, {1, 1}}, LayerConfig{0, 0, {0, 1}}};
    Router router(model, layouts);
    const Request batch[]{{0,0}, {0,1}, {0,1}, {0,2}, {0,1}, {0,2}, {0,3}, {0,1},
                          {1,1}, {1,1}};
    const std::array expected{FastCoreMid, ColdMiss, FastDynLow, ColdMiss, HostLow,
                              HostMid, ColdMiss, ColdMiss, ColdMiss, HostLow};
    std::array<Tier, 10> output{};
    CHECK(router.route_batch(batch, output) == RouteStatus::Ok);
    CHECK(output == expected);
    CHECK(router.counters() == Counters{{1, 1, 1, 2, 5}, 4});
    CHECK(router.counters().hits() + router.counters().misses() == 10);
    CHECK(router.cold_bytes() == 44);
    CHECK(router.audit());
    CHECK(router.contains({0, 1}, FastDynLow));
    CHECK(router.contains({0, 1}, HostMid));
    CHECK(router.contains({0, 3}, HostLow));
    CHECK(router.contains({1, 1}, HostLow));
    CHECK(!router.contains({1, 1}, FastDynLow));

    const auto stats = router.counters();
    const Request invalid_expert[]{{0, 4}, {0, 5}};
    const Request invalid_layer[]{{0, 4}, {2, 1}};
    std::array<Tier, 2> buffer{HostMid, HostMid};
    CHECK(router.route_batch(invalid_expert, buffer) == RouteStatus::InvalidRequest);
    CHECK(router.route_batch(invalid_layer, buffer) == RouteStatus::InvalidRequest);
    CHECK(router.route_batch(batch, buffer) == RouteStatus::OutputSizeMismatch);
    CHECK(router.route_batch({}, {}) == RouteStatus::Ok);
    CHECK(router.route_batch({}) == RouteStatus::Ok);
    CHECK(buffer == std::array{HostMid, HostMid});
    CHECK(stats == router.counters());
    CHECK(!router.contains({0, 4}, FastDynLow));
    CHECK(router.contains({0, 3}, HostLow));

    router.clear_counters();
    CHECK(router.counters().total() == 0);
    CHECK(step(router, 1) == FastDynLow);
    router.reset();
    CHECK(router.counters().total() == 0);
    CHECK(router.usage(0, FastCoreMid).occupied == 1);
    CHECK(router.usage(0, HostMid).occupied == 0);
    CHECK(router.route_batch(batch) == RouteStatus::Ok);
    CHECK(stats == router.counters());

    Router independent({{1, 4, 1}, 10, 4}, LayerConfig{0, 2, {1, 0}});
    CHECK(step(independent, 2) == ColdMiss);
    CHECK(step(independent, 3) == ColdMiss);
    CHECK(!independent.contains({0, 2}, HostMid));
    CHECK(step(independent, 2) == FastDynLow);
    CHECK(independent.contains({0, 3}, HostMid));
}
