#include "support.hpp"

int main() {
    using namespace mem_plan;
    auto p = test::fixture();
    auto& h = p.hardware;
    h.vram_gib_s = 256;
    h.pinned_gib_s = 16;
    h.pageable_gib_s = 8;
    h.nvme_gib_s = 2;
    h.nvme_read_us = 70;
    p.request.base_decode_us = 10;
    const auto plan = mem_plan::solve(p);
    test::verify(p, plan);
    const double slot = 3e6 / 1024;
    const double read = (slot * 3 + 257. * 4096 * 1e6 / GiB) / 256;
    const double miss = 0.25 * slot / 16 + 0.25 * slot / 8 + 0.5 * (slot / 2 + 70);
    CHECK(plan.layers.front().vram_hit == 0.5);
    CHECK(plan.pinned_hit == 0.25 && plan.pageable_hit == 0.25);
    CHECK(test::close(plan.latency_us, 10 + read + miss));
    CHECK(test::close(plan.weighted_kl, 0.095 * 5));
    CHECK(test::close(plan.tokens_per_second, 1e6 / (10 + read + miss)));

    h.ram_total += 3 * MiB;
    h.pinned_limit += 3 * MiB;
    h.vram_total += 3 * MiB;
    p.request.min_dyn_slots = 2;
    p.staging = {{2, 0.25}};
    const auto pipelined = mem_plan::solve(p);
    CHECK(test::close(pipelined.latency_us, 10 + read + 0.25 * miss));
    p.staging.push_back({1, 1});
    CHECK(mem_plan::solve(p).staging.buffers == 2);

    // One dense upgrade fits. Its KL value depends on layer sensitivity.
    Problem dense;
    dense.model.layers = {{16 * MiB, 0}, {16 * MiB, 0}};
    dense.model.layers[0].sensitivity.weights = 100;
    dense.hardware.vram_total = 19 * MiB;
    dense.request.kl_penalty_us = 0;
    const auto fast = mem_plan::solve(dense);
    CHECK(fast.weight_bytes == 6 * MiB);
    dense.request.kl_penalty_us = 1e6;
    const auto accurate = mem_plan::solve(dense);
    CHECK(accurate.layers.front().weights == Precision::fp8);
    CHECK(accurate.layers.back().weights == Precision::bit1_5);
    CHECK(accurate.weighted_kl < fast.weighted_kl);
    CHECK(accurate.tokens_per_second < fast.tokens_per_second);
}
