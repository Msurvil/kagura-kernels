#include "check.hpp"

#include <pcie_moe/simulation.hpp>

#include <array>
#include <cstdio>

namespace sim = pcie_moe::sim;

namespace {

void verify(std::uint32_t seed_offset) {
    for (const auto scenario : {sim::Scenario::steady, sim::Scenario::dma,
                                sim::Scenario::thermal, sim::Scenario::combined}) {
        pcie_moe::SplitBalancer controller;
        std::array<std::size_t, 3> settled{};
        std::array<double, 3> worst_after_nine{};
        std::array<std::size_t, 3> worst_layer{};
        for (std::size_t round = 0; round < sim::rounds; ++round) {
            const std::size_t phase = round < sim::onset ? 0 : round < sim::recovery ? 1 : 2;
            const auto elapsed = round - (phase == 0 ? 0 : phase == 1 ? sim::onset : sim::recovery);
            for (std::size_t i = 0; i < pcie_moe::layer_count; ++i) {
                const auto layer = sim::fixture(scenario, round, i);
                const auto split = controller.decide(i, layer.work);
                const auto t = sim::execute(layer, split.alpha_pi);
                const double reference = sim::oracle(layer).makespan_ns;
                const double gap = t.makespan_ns() / reference - 1.0;
                CHECK(gap >= -1e-12);
                if (gap > 0.02) {
                    settled[phase] = elapsed + 1;
                }
                if (elapsed >= 9 && gap > worst_after_nine[phase]) {
                    worst_after_nine[phase] = gap;
                    worst_layer[phase] = i;
                }
                const auto seed = static_cast<std::uint32_t>(round * pcie_moe::layer_count + i);
                CHECK(controller.observe(i, layer.work, split.alpha_pi, sim::noisy(t, seed + seed_offset)));
            }
        }
        for (std::size_t phase = 0; phase < 3; ++phase) {
            std::printf("scenario %d phase %zu settled %zu worst after nine %.4f%% layer %zu\n",
                        static_cast<int>(scenario), phase, settled[phase],
                        100.0 * worst_after_nine[phase], worst_layer[phase]);
            CHECK(settled[phase] < 10);
        }
    }
}

} // namespace

int main() {
    for (const auto seed : {0U, 1249U, 1'000'003U, 0xA55A1234U}) {
        ::verify(seed);
    }
}
