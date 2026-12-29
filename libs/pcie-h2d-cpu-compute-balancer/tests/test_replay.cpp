#include "check.hpp"

#include <pcie_moe/simulation.hpp>

#include <bit>
#include <cstdint>

namespace sim = pcie_moe::sim;

namespace {

constexpr bool same_bits(double a, double b) {
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

void visit(pcie_moe::SplitBalancer& c, std::size_t round, std::size_t i) {
    const auto layer = sim::fixture(sim::Scenario::combined, round, i);
    const auto split = c.decide(i, layer.work);
    CHECK(split.alpha_pi == c.decide(i, layer.work).alpha_pi);
    const auto t = sim::execute(layer, split.alpha_pi);
    const auto seed = static_cast<std::uint32_t>(round * pcie_moe::layer_count + i);
    CHECK(c.observe(i, layer.work, split.alpha_pi, sim::noisy(t, seed)));
}

} // namespace

int main() {
    pcie_moe::SplitBalancer forward;
    pcie_moe::SplitBalancer reverse;
    for (std::size_t round = 0; round < sim::rounds; ++round) {
        for (std::size_t i = 0; i < pcie_moe::layer_count; ++i) {
            ::visit(forward, round, i);
            ::visit(reverse, round, pcie_moe::layer_count - i - 1);
        }
        for (std::size_t i = 0; i < pcie_moe::layer_count; ++i) {
            const auto& a = forward.state(i);
            const auto& b = reverse.state(i);
            CHECK(::same_bits(a.last_alpha, b.last_alpha));
            CHECK(::same_bits(a.slack_ns, b.slack_ns));
            CHECK(::same_bits(a.integral, b.integral));
            CHECK(::same_bits(a.proportional, b.proportional));
            CHECK(::same_bits(a.rates.pcie_gbps, b.rates.pcie_gbps));
            CHECK(::same_bits(a.rates.cpu_moe_gbps, b.rates.cpu_moe_gbps));
            CHECK(::same_bits(a.rates.gpu_compute_gbps, b.rates.gpu_compute_gbps));
            CHECK(a.last_work == b.last_work && a.holding == b.holding);
        }
    }
}
