#include "check.hpp"

#include <pcie_moe/simulation.hpp>

#include <algorithm>
#include <stdexcept>

namespace sim = pcie_moe::sim;

int main() {
    // All durations in ns. Each RAM tile copies in 10 and computes in 5.
    const sim::Hardware hardware{{10, 8, 20}, 5, 20, 10, 0, 0};
    sim::Layer example{{16, 0, 0, 100}, hardware};
    const auto ram = sim::execute(example, 0.5);
    CHECK(ram.cpu_lane_ns == 110 && ram.cpu_active_ns == 100);
    CHECK(ram.gpu_lane_ns == 85);
    CHECK(ram.h2d_active_ns == 80 && ram.gpu_active_ns == 40);
    CHECK(ram.makespan_ns() == 110);
    example.work.vram_hits = 20; // Copy completes during VRAM compute.
    CHECK(sim::execute(example, 0.5).gpu_lane_ns == 140);
    example.work = {0, 4, 0, 100}; // Disk tiles arrive at 40, 60, 80, 100.
    CHECK(sim::execute(example, 0.0).gpu_lane_ns == 115);
    example.work = {0, 0, 4, 100};
    CHECK(sim::execute(example, 0.0).gpu_lane_ns == 20);
    CHECK(sim::oracle(example).alpha == 0.0);
    example.work = {};
    CHECK(sim::oracle(example).makespan_ns == 0.0);
    example.work = {1, 0, 0, 100};
    example.hardware.cpu_launch_ns = 1000;
    CHECK(sim::oracle(example).alpha == 0.0);
    example.hardware.cpu_launch_ns = 0;
    example.hardware.copy_launch_ns = 1000;
    CHECK(sim::oracle(example).alpha == 1.0);

    bool rejected = false;
    try {
        (void)sim::execute(example, -0.1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected);
    for (std::size_t i = 0; i < pcie_moe::layer_count; ++i) {
        const auto base = sim::fixture(sim::Scenario::steady, sim::onset, i);
        const auto dma = sim::fixture(sim::Scenario::dma, sim::onset, i);
        const auto hot = sim::fixture(sim::Scenario::thermal, sim::onset, i);
        const auto restored = sim::fixture(sim::Scenario::combined, sim::recovery, i);
        CHECK(dma.hardware.rates.pcie_gbps < base.hardware.rates.pcie_gbps);
        CHECK(dma.hardware.rates.cpu_moe_gbps == base.hardware.rates.cpu_moe_gbps);
        NEAR(hot.hardware.rates.cpu_moe_gbps / base.hardware.rates.cpu_moe_gbps,
             4.6 / 5.2, 1e-14);
        CHECK(hot.hardware.rates.pcie_gbps == base.hardware.rates.pcie_gbps);
        CHECK(restored.hardware.rates.pcie_gbps == base.hardware.rates.pcie_gbps);
        CHECK(restored.hardware.rates.cpu_moe_gbps == base.hardware.rates.cpu_moe_gbps);
        for (const auto& layer : {base, dma, hot}) {
            const auto best = sim::oracle(layer);
            CHECK(best.alpha >= 0.0 && best.alpha <= 1.0);
            CHECK(sim::execute(layer, best.alpha).makespan_ns() == best.makespan_ns);
            double grid = sim::execute(layer, 0.0).makespan_ns();
            for (int step = 1; step <= 4096; ++step) {
                grid = std::min(grid, sim::execute(layer, step / 4096.0).makespan_ns());
            }
            CHECK(best.makespan_ns <= grid * (1.0 + 1e-14));
            CHECK(grid <= best.makespan_ns * 1.001);
        }
    }
}
