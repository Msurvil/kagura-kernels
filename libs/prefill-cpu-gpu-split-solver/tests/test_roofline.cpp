#include "checks.hpp"

int main() {
    ps::Hardware hw{160, 125, 32, 1000, 8, 128, 2, 250};
    std::array<ps::Expert, ps::max_tokens> experts{};
    for (std::uint32_t n = 1; n <= ps::max_tokens; ++n) {
        experts[n - 1] = {n, n, 1'024'000};
    }
    const ps::Layer layer(experts, hw);
    CHECK(layer.status() == ps::Status::ok);
    CHECK(layer.costs().size() == ps::max_tokens);
    for (const auto& cost : layer.costs()) {
        const auto n = cost.expert.tokens;
        const auto cpu = std::max(8192u, 128u * n);
        const auto gpu = std::max(1024u, 8u * n);
        ::test::close(cost.cpu_gemm_ns, cpu);
        ::test::close(cost.h2d_ns, 32000);
        ::test::close(cost.gpu_gemm_ns, gpu);
        CHECK(cost.cpu_ticks == (cpu + 249) / 250);
        CHECK(cost.gpu_ticks == (gpu + 32000 + 249) / 250);
    }

    hw.bytes_per_weight = 0.5;
    hw.quantum_ns = 300;
    const ps::Layer packed(std::span{experts}.last(1), hw);
    const auto& cost = packed.costs().front();
    ::test::close(cost.cpu_gemm_ns, 131072);
    ::test::close(cost.gpu_gemm_ns, 8192);
    CHECK(cost.gpu_ticks == 134); // Round once after adding H2D and GEMM.
    ::test::close(packed.threshold(0).timing.makespan_us(), 40.2);
}
