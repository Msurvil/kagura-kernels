#include "check.hpp"

int main() {
    using ttft::Architecture;
    constexpr std::array rates{&ttft::Hardware::nvme_gbps, &ttft::Hardware::ddr5_gbps,
                               &ttft::Hardware::pcie_gbps, &ttft::Hardware::gpu_tflops,
                               &ttft::Hardware::cpu_tflops};
    const ttft::Simulator simulator;
    for (auto arch : test::architectures) {
        double previous = 0;
        for (auto n : ttft::prompt_sweep) {
            const ttft::Request req{n, n / 4, n / 8};
            const auto base = simulator.simulate(req, arch);
            test::check(base.ttft_ms > previous);
            previous = base.ttft_ms;
            for (auto rate : rates) {
                ttft::Config config;
                config.hardware.*rate *= 2;
                const auto faster = ttft::Simulator(config).simulate(req, arch);
                test::check(faster.ttft_ms <= base.ttft_ms * (1 + 1e-12));
                test::near(faster.work.h2d_bytes, base.work.h2d_bytes);
            }
        }
    }
    for (auto n : ttft::prompt_sweep) {
        const auto naive = simulator.simulate({n}, Architecture::naive);
        const auto ring = simulator.simulate({n}, Architecture::ring);
        test::check(ring.ttft_ms <= naive.ttft_ms);
        test::near(naive.work.ddr5_bytes, ring.work.ddr5_bytes);
        test::near(naive.work.gpu_flops, ring.work.gpu_flops);
    }

    ttft::Config config;
    config.cpu_singletons = false;
    const ttft::Simulator no_split(config);
    const auto ring = no_split.simulate({1'024}, Architecture::ring);
    const auto full = no_split.simulate({1'024}, Architecture::stacked);
    const auto prefix = no_split.simulate({1'024, 512}, Architecture::stacked);
    const auto skip = no_split.simulate({1'024, 0, 512}, Architecture::stacked);
    test::near(full.ttft_ms, ring.ttft_ms);
    test::check(prefix.ttft_ms < full.ttft_ms);
    test::check(skip.ttft_ms <= prefix.ttft_ms);
    test::check(skip.work.attention_flops < prefix.work.attention_flops);
    test::near(skip.work.moe_flops, prefix.work.moe_flops);

    double prior_ms = full.ttft_ms;
    for (auto hot : {32U, 64U, 128U}) {
        config.model.vram_experts = hot;
        config.model.ram_experts = 128 - hot;
        const auto resident = ttft::Simulator(config).simulate({1'024}, Architecture::ring);
        test::check(resident.ttft_ms < prior_ms);
        prior_ms = resident.ttft_ms;
        test::near(resident.work.nvme_bytes, 0);
        if (hot == 128) {
            test::near(resident.work.ddr5_bytes, 0);
            test::near(resident.sol_pct, 100);
            test::near(resident.bottleneck_pct.gpu, 100);
        }
    }

    // Merging adjacent chunks can only remove duplicate expert reads.
    double prior_bytes = 1e30;
    for (auto chunk : {1U, 4U, 64U, 1'024U}) {
        ttft::Config merged;
        merged.chunk_tokens = chunk;
        const auto r = ttft::Simulator(merged).simulate({1'024}, Architecture::ring);
        test::check(r.work.h2d_bytes < prior_bytes);
        prior_bytes = r.work.h2d_bytes;
        test::near(r.work.attention_flops, ring.work.attention_flops);
        test::near(r.work.moe_flops, ring.work.moe_flops);
    }
}
