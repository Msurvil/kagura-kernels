#include "check.hpp"

int main() {
    using ttft::Architecture;
    auto config = test::unit_config();
    config.model = {2, 5, 2, 2, 3, 100, 1, 2};
    config.chunk_tokens = 2;
    const ttft::Simulator simulator(config);
    const std::array<ttft::ExpertId, 20> trace{
        4, 4,  1, 1,  0, 1,  1, 3,  4, 4,
        2, 2,  0, 0,  0, 4,  2, 3,  0, 1};
    std::array<ttft::Step, 4> steps;
    const ttft::Request request{5, 1, 1};
    const auto result = simulator.replay(request, Architecture::stacked, trace, steps);
    test::check(result.steps == 4 && result.executed_tokens == 3);
    for (std::size_t i = 0; i < steps.size(); ++i) {
        test::check(steps[i].layer == i / 2);
        test::check(steps[i].first_token == (i % 2 == 0 ? 2U : 4U));
        test::check(steps[i].context_tokens == (i % 2 == 0 ? 1U : 3U));
        test::check(steps[i].tokens == (i % 2 == 0 ? 2U : 1U));
    }
    const auto& first = steps[0].work;
    test::near(first.active.unique(), 3);
    test::near(first.cpu_experts, 1);
    test::near(first.h2d_bytes, 100);
    test::near(first.nvme_bytes, 100);
    test::near(first.attention_flops, 40);
    test::near(first.cpu_flops, 36);
    test::near(first.gpu_flops, 148);
    test::near(steps[1].work.active.nvme, 1);
    test::near(steps[1].work.cpu_experts, 0);
    test::near(steps[2].work.cpu_experts, 3);
    test::near(steps[2].work.h2d_bytes, 0);
    test::near(steps[3].work.active.vram, 1);
    test::near(result.work.assignments, 12);
    test::near(result.work.cpu_experts, 5);
    test::near(result.work.nvme_bytes, 400);
    test::near(result.work.h2d_bytes, 200);
    test::near(result.work.ddr5_bytes, 1'100);
    test::near(result.work.attention_flops, 144);

    const auto ring = simulator.replay(request, Architecture::ring, trace);
    test::check(ring.executed_tokens == 5 && ring.steps == 6);
    test::near(ring.work.cpu_experts, 0);
    test::near(ring.work.attention_flops, 240);
    config.cpu_singletons = false;
    const auto gpu = ttft::Simulator(config).replay(request, Architecture::stacked, trace);
    test::near(gpu.work.h2d_bytes, 700);
    test::near(gpu.work.nvme_bytes, result.work.nvme_bytes);
    test::near(gpu.work.ddr5_bytes, result.work.ddr5_bytes);
    test::near(gpu.work.gpu_flops, result.work.gpu_flops + result.work.cpu_flops);
}
