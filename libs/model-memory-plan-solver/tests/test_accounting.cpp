#include "support.hpp"

int main() {
    using namespace mem_plan;
    auto p = test::fixture();
    const auto plan = mem_plan::solve(p);
    test::verify(p, plan);
    CHECK(plan.vram_used + p.hardware.wddm_headroom == p.hardware.vram_total);
    CHECK(plan.kv_pages == 51);
    CHECK(plan.pinned_slots == 1 && plan.pageable_slots == 1);
    CHECK(plan.slot_bytes == 3 * MiB);
    CHECK(plan.staging.buffers == 1);
    CHECK(plan.layers[0].tail == Precision::bit1_5);
    CHECK(plan.layers[0].weights == Precision::bit1_5);
    CHECK(plan.layers[0].dyn_vram_slots == 2);

    p.hardware = {GiB, GiB, GiB};
    p.request.min_ctx_pages = 77;
    p.request.kl_penalty_us = 1e8;
    p.model.layers.push_back({12345, 256});
    const auto ample = mem_plan::solve(p);
    test::verify(p, ample);
    CHECK(ample.kv_pages == 77);
    CHECK(ample.layers[0].static_core == 2);
    CHECK(ample.layers[0].dyn_vram_slots == 2);
    CHECK(ample.layers[1].dyn_vram_slots == 0);
    CHECK(ample.layers[1].weights == Precision::fp8);
    CHECK(ample.pinned_slots == 4 && ample.pageable_slots == 0);
    CHECK(ample.weighted_kl == 0);

    // The disk image alone limits expert precision while dense weights fit.
    for (auto q : {Precision::fp8, Precision::mxfp4, Precision::int2, Precision::bit1_5}) {
        p.request.min_dyn_slots = 4;
        p.hardware.nvme_total = p.model.fixed_nvme + 4 * test::size_at(16 * MiB, q);
        auto constrained = mem_plan::solve(p);
        test::verify(p, constrained);
        CHECK(constrained.layers[0].tail == q);
        CHECK(constrained.layers[0].weights == Precision::fp8);
    }
}
