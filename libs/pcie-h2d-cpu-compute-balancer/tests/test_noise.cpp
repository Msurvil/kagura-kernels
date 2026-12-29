#include "check.hpp"

#include <pcie_moe/simulation.hpp>

namespace sim = pcie_moe::sim;

int main() {
    // Alternate bias at the extremes of the noise envelope, including the
    // service timers. The measured FF moves but the actuator stays put.
    const pcie_moe::Workload w{2, 0, 0, 1000};
    pcie_moe::SplitBalancer balanced({10, 10, 100});
    bool ff_moved = false;
    for (int k = 0; k < 4096; ++k) {
        const double jitter = k % 2 == 0 ? 0.25 : -0.25;
        const pcie_moe::Timings t{100 + jitter, 100 - jitter, 100 + jitter,
                                  100 - jitter, 10 + jitter / 10};
        const auto a = balanced.decide(0, w);
        CHECK(a.alpha_pi == 0.5);
        CHECK(balanced.observe(0, w, a.alpha_pi, t));
        ff_moved = ff_moved || a.alpha_ff != 0.5;
    }
    CHECK(ff_moved);
    CHECK(balanced.observe(0, w, 0.5, {120, 100}));
    CHECK(balanced.decide(0, w).alpha_pi > 0.5);

    // Start cold and check every layer for any change after warmup.
    pcie_moe::SplitBalancer controller;
    for (std::size_t i = 0; i < pcie_moe::layer_count; ++i) {
        const auto layer = sim::fixture(sim::Scenario::steady, 0, i);
        const auto best = sim::oracle(layer);
        double previous = 0.0;
        for (std::uint32_t k = 0; k < 1056; ++k) {
            const auto a = controller.decide(i, layer.work);
            const auto t = sim::execute(layer, a.alpha_pi);
            if (k >= 32) {
                CHECK(a.alpha_pi == previous);
                CHECK(t.makespan_ns() <= best.makespan_ns * 1.02);
            }
            previous = a.alpha_pi;
            const auto seed = static_cast<std::uint32_t>(k * pcie_moe::layer_count + i);
            CHECK(controller.observe(i, layer.work, a.alpha_pi, sim::noisy(t, seed)));
        }
    }
}
