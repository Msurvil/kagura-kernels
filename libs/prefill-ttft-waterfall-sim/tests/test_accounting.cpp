#include "check.hpp"

namespace {

void verify(const ttft::Config& config, const ttft::Request& req, const ttft::Result& r) {
    const auto& w = r.work;
    const auto& m = config.model;
    const auto& h = config.hardware;
    const double n = r.executed_tokens;
    const double prefix = r.architecture == ttft::Architecture::stacked ? req.prefix_tokens : 0;
    const double bytes = static_cast<double>(m.expert_bytes);
    test::near(w.assignments, n * m.top_k * m.layers);
    test::check(w.active.unique() <= w.assignments * (1 + 1e-11));
    test::near(w.nvme_bytes, w.active.nvme * bytes);
    test::near(w.h2d_bytes + w.cpu_bytes, (w.active.ram + w.active.nvme) * bytes);
    test::near(w.cpu_bytes, w.cpu_experts * bytes);
    test::near(w.ddr5_bytes, w.nvme_bytes + w.h2d_bytes + w.cpu_bytes);
    test::near(w.attention_flops, 2.0 * m.hidden * m.layers * n * (2 * prefix + n + 1));
    test::near(w.moe_flops, 6.0 * m.hidden * m.intermediate * w.assignments);
    test::near(w.gpu_flops + w.cpu_flops, w.attention_flops + w.moe_flops);
    test::near(w.cpu_flops, 6.0 * m.hidden * m.intermediate * w.cpu_experts);

    const auto& d = r.demand_ms;
    test::near(d.nvme, w.nvme_bytes / 1e6 / h.nvme_gbps);
    test::near(d.ddr5, w.ddr5_bytes / 1e6 / h.ddr5_gbps);
    test::near(d.pcie, w.h2d_bytes / 1e6 / h.pcie_gbps);
    test::near(d.gpu, w.gpu_flops / 1e9 / h.gpu_tflops);
    test::near(d.cpu, w.cpu_flops / 1e9 / h.cpu_tflops);
    const double serial = d.nvme + d.ddr5 + d.pcie + d.gpu + d.cpu;
    if (r.architecture == ttft::Architecture::naive) {
        test::near(r.ttft_ms, serial);
    }
    test::check(r.ttft_ms <= serial * (1 + 1e-11));
    test::near(r.sol_ms, std::max({d.nvme, d.ddr5, d.pcie, d.gpu, d.cpu}));
    test::check(r.ttft_ms >= r.sol_ms * (1 - 1e-11));
    test::near(r.sol_pct, 100 * r.sol_ms / r.ttft_ms);
    test::near(r.tokens_per_second * r.ttft_ms, 1'000.0 * r.prompt_tokens);
    const auto& c = r.critical_ms;
    const auto& pct = r.bottleneck_pct;
    test::near(c.nvme + c.pcie + c.cpu + c.gpu, r.ttft_ms);
    test::near(pct.nvme + pct.pcie + pct.cpu + pct.gpu, 100);
    test::check(pct.nvme >= 0 && pct.pcie >= 0 && pct.gpu >= 0 && pct.cpu >= 0);
}

} // namespace

int main() {
    for (auto chunk : {31U, 512U, 65'536U}) {
        ttft::Config config;
        config.chunk_tokens = chunk;
        config.model.layers = 5;
        const ttft::Simulator simulator(config);
        for (auto n : ttft::prompt_sweep) {
            const ttft::Request request{n, n / 4, n / 8};
            for (auto arch : test::architectures) {
                ::verify(config, request, simulator.simulate(request, arch));
            }
        }
    }
}
