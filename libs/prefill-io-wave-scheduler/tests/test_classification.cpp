#include "support.hpp"

#include <array>

int main() {
    using namespace prefill_io;
    static_assert(prefill_io::classify({1, 1, true, true}) == Residency::VramResident);
    static_assert(prefill_io::classify({1, 1, false, true}) == Residency::RamResident);
    static_assert(prefill_io::classify({1, 1}) == Residency::StorageCold);

    std::array<Expert, 8> layer{{
        {7, 2}, {4, 6, false, true}, {1, 4, true}, {0, 0},
        {0, 8, true}, {8, 1, true, true}, {3, 4, false, true}, {2, 8}
    }};
    WaveScheduler plan(layer.size());
    CHECK(plan.plan(layer, {8, 1}) == Status::Ok);
    CHECK(test::equal_ids(plan.compute_order(), {2, 5, 1, 6, 0, 7}));
    CHECK(test::equal_ids(plan.vram_order(), {2, 5}));
    CHECK(test::equal_ids(plan.ram_order(), {1, 6}));
    CHECK(test::equal_ids(plan.cold_order(), {0, 7}));
    layer[0] = {};
    CHECK(plan.experts()[0].tok_cnt == 7);
    CHECK(plan.experts()[0].bytes == 2);

    layer[7] = {};
    CHECK(plan.plan(layer, {0, 0}) == Status::Ok);
    CHECK(test::equal_ids(plan.compute_order(), {2, 5, 1, 6}));
    CHECK(plan.cold_order().empty());
    CHECK(plan.waves().empty());
    layer.fill({});
    CHECK(plan.plan(layer, {}) == Status::Ok);
    CHECK(plan.experts().size() == layer.size());
    CHECK(plan.compute_order().empty());
    CHECK(plan.vram_order().empty() && plan.ram_order().empty());
    CHECK(plan.waves().empty());
}
