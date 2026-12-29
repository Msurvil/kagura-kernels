#include "test.hpp"

#include <limits>
#include <vector>

using namespace dualram;

int main() {
    const Model model{{64, 256, 8}, 8 * MiB, 4 * MiB, 50 * GiB, 12 * GiB};
    const LayerConfig config{16, 16, {80, 40}, Policy::LRU, Policy::SLRU, Policy::SLRU};
    Router router(model, config);
    std::vector<Request> trace;
    for (std::uint32_t layer = 0; layer < 64; ++layer)
        for (std::uint32_t id = 0; id < 256; ++id)
            trace.push_back({layer, id});
    for (int pass = 0; pass < 4; ++pass) {
        CHECK(router.route_batch(trace) == RouteStatus::Ok);
        std::uint64_t host = 0, vram = 0;
        for (std::uint32_t layer = 0; layer < 64; ++layer) {
            for (auto tier : {Tier::FastCoreMid, Tier::FastDynLow, Tier::HostMid, Tier::HostLow}) {
                const auto u = router.usage(layer, tier);
                const auto bytes = tier == Tier::HostMid || tier == Tier::FastCoreMid
                                 ? model.mid_bytes : model.low_bytes;
                CHECK(u.occupied == u.capacity);
                CHECK(u.used_bytes == u.occupied * bytes);
                CHECK(u.used_bytes == u.reserved_bytes);
                if (tier == Tier::HostMid || tier == Tier::HostLow) host += u.used_bytes;
                else vram += u.used_bytes;
            }
            CHECK(router.usage(layer, Tier::HostMid).used_bytes == 640 * MiB);
            CHECK(router.usage(layer, Tier::HostLow).used_bytes == 160 * MiB);
        }
        CHECK(host == model.host_budget_bytes);
        CHECK(vram == model.vram_budget_bytes);
        CHECK(router.audit());
    }
    CHECK(router.counters().total() == 4 * trace.size());
    auto too_small = model;
    --too_small.host_budget_bytes;
    expect_throw<std::invalid_argument>([&] { Router bad(too_small, config); });
    too_small = model;
    --too_small.vram_budget_bytes;
    const std::vector<LayerConfig> layers(64, config);
    expect_throw<std::invalid_argument>([&] { Router bad(too_small, layers); });
    expect_throw<std::invalid_argument>([&] { Router bad(model, std::span(layers).first(63)); });
    for (auto bad_layout : {LayerConfig{257}, LayerConfig{16, 241}, LayerConfig{16, 0, {240, 1}},
                            LayerConfig{0, 0, {}, static_cast<Policy>(77)}})
        expect_throw<std::invalid_argument>([&] { Router bad(model, bad_layout); });

    for (auto bad_topology : {Topology{0, 1, 1}, Topology{1, 0, 1},
                              Topology{1, 1, 0}, Topology{1, 2, 3}})
        expect_throw<std::invalid_argument>([&] { Router bad({bad_topology, 2, 1}, LayerConfig{}); });
    for (auto bad_model : {Model{{1, 1, 1}, 1, 2}, Model{{1, 1, 1}, 1, 0}})
        expect_throw<std::invalid_argument>([&] { Router bad(bad_model, LayerConfig{}); });

    const auto max = std::numeric_limits<std::uint64_t>::max();
    const Model huge{{1, 3, 1}, max, 1, max};
    for (auto split : {HostSplit{2, 0}, HostSplit{1, 1}})
        expect_throw<std::overflow_error>([&] { Router bad(huge, LayerConfig{0, 0, split}); });
    expect_throw<std::overflow_error>([&] {
        Router bad({{2, 1, 1}, max, 1, max}, LayerConfig{0, 0, {1, 0}});
    });
    Router full(huge, LayerConfig{0, 0, {1, 0}});
    CHECK(step(full, 0) == Tier::ColdMiss);
    CHECK(full.cold_bytes() == max);
    CHECK(step(full, 1) == Tier::ColdMiss);
    expect_throw<std::overflow_error>([&] { (void)full.cold_bytes(); });

    Router empty({{1, 1, 1}, 4, 3, 0, 0}, LayerConfig{});
    CHECK(step(empty, 0) == Tier::ColdMiss);
    CHECK(step(empty, 0) == Tier::ColdMiss);
    CHECK(empty.cold_bytes() == 6);
    constexpr auto max_id = std::numeric_limits<std::uint32_t>::max();
    Router pinned({{1, max_id, 1}, 1, 1}, LayerConfig{max_id});
    CHECK(step(pinned, max_id - 1) == Tier::FastCoreMid);
    const Request out_of_range[]{Request{0, max_id}};
    CHECK(pinned.route_batch(out_of_range) == RouteStatus::InvalidRequest);
    expect_throw<std::out_of_range>([&] { (void)empty.usage(1, Tier::HostLow); });
    expect_throw<std::out_of_range>([&] { (void)empty.contains({0, 1}, Tier::HostLow); });
    expect_throw<std::invalid_argument>([&] { (void)empty.usage(0, Tier::ColdMiss); });
    expect_throw<std::invalid_argument>([&] { (void)empty.contains({0, 0}, Tier::ColdMiss); });
}
