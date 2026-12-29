#include "check.hpp"

int main() {
    using ttft::Architecture;
    auto config = test::unit_config();
    const ttft::Simulator single(config);
    // One token costs 2 ms attention, 2 NVMe, 1 + 1 DDR5, 2 H2D, 3 GPU MoE.
    const auto naive = single.simulate({1}, Architecture::naive);
    test::near(naive.ttft_ms, 11);
    test::near(naive.critical_ms.nvme, 3);
    test::near(naive.critical_ms.pcie, 3);
    test::near(naive.critical_ms.gpu, 5);
    test::near(naive.sol_ms, 5);
    test::near(naive.sol_pct, 500.0 / 11);
    const auto ring = single.simulate({1}, Architecture::ring);
    test::near(ring.ttft_ms, 9);
    test::near(ring.critical_ms.gpu, 3);
    const auto stacked = single.simulate({1}, Architecture::stacked);
    test::near(stacked.ttft_ms, 10);
    test::near(stacked.critical_ms.cpu, 7);
    test::near(stacked.demand_ms.cpu, 6);
    test::near(stacked.bottleneck_pct.cpu, 70);

    config.model.layers = 6;
    std::array<ttft::Step, 6> steps;
    const auto pipeline = ttft::Simulator(config).simulate({1}, Architecture::ring, steps);
    test::near(steps[0].nvme_start_ms, 0);
    test::near(steps[0].nvme_end_ms, 2);
    test::near(steps[0].ddr5_end_ms, 4);
    test::near(steps[0].h2d_end_ms, 6);
    test::near(steps[1].nvme_start_ms, 2);
    test::near(steps[3].nvme_start_ms, 6);
    test::near(steps[4].nvme_start_ms, steps[0].done_ms);
    test::near(steps[5].nvme_start_ms, steps[1].done_ms);
    test::near(pipeline.ttft_ms, 9 + 5 * 5);
    test::near(pipeline.critical_ms.gpu, 28);
    test::near(pipeline.sol_ms, 30);

    config.model = {1, 2, 1, 1, 1, 1'000'000, 1, 0};
    config.hardware.cpu_tflops = 0.5e-9;
    const std::array<ttft::ExpertId, 3> trace{0, 0, 1};
    const auto fork = ttft::Simulator(config).replay({3}, Architecture::stacked, trace, steps);
    test::near(steps[0].attention_end_ms, 12);
    test::near(steps[0].gpu_end_ms, 18);
    test::near(steps[0].cpu_end_ms, 24);
    test::near(fork.ttft_ms, 24);
    test::near(fork.critical_ms.gpu, 12);
    test::near(fork.critical_ms.cpu, 12);
    test::near(fork.sol_pct, 75);

    // The only cold weight is for the CPU. VRAM hits start at 12 ms while
    // that weight is still on disk, and need no H2D dependency.
    config.hardware.nvme_gbps = 1.0 / 14;
    config.hardware.cpu_tflops = 6e-9;
    const auto independent = ttft::Simulator(config).replay({3}, Architecture::stacked,
                                                             trace, steps);
    test::near(steps[0].nvme_end_ms, 14);
    test::near(steps[0].h2d_end_ms, 0);
    test::near(steps[0].cpu_end_ms, 17);
    test::near(steps[0].gpu_end_ms, 18);
    test::near(independent.ttft_ms, 18);
    test::near(independent.bottleneck_pct.gpu, 100);
}
