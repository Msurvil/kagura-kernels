#include "check.hpp"

#include <pcie_moe/balancer.hpp>

#include <cmath>

int main() {
    const pcie_moe::Workload w{2, 0, 0, 100};
    const pcie_moe::Rates r{10.0, 10.0, 40.0};
    pcie_moe::SplitBalancer c(r, {0.5, 0.25, 0.5, 0.1, 0.001});
    CHECK(c.decide(0, w).alpha_pi == 0.5);
    // 4 ns of slack divided by 40 ns per unit split.
    CHECK(c.observe(0, w, 0.5, {14, 10}));
    NEAR(c.state(0).proportional, 0.025, 1e-15);
    NEAR(c.state(0).integral, 0.05, 1e-15);
    NEAR(c.decide(0, w).alpha_pi, 0.575, 1e-15);
    CHECK(c.observe(0, w, 0.575, {10, 14}));
    NEAR(c.state(0).slack_ns, -4.0, 0.0);
    NEAR(c.state(0).integral, 0.0, 1e-15);
    NEAR(c.decide(0, w).alpha_pi, 0.475, 1e-15);

    // Apply a rate change with ample actuator headroom for the residual.
    pcie_moe::SplitBalancer tracking(r, {0.5, 0.25, 0.5, 1.0, 0.001});
    CHECK(tracking.observe(1, w, 0.5, {20, 10, 20, 10, 2.5}));
    NEAR(tracking.state(1).integral, 0.5 * (10.0 / (20.0 + 200.0 / 7.5) -
        (10.0 / 17.5 - 0.5)), 1e-14);
    NEAR(tracking.decide(1, w).alpha_ff, 10.0 / 17.5, 1e-15);

    // Force each rail, dwell, then reverse the error and leave immediately.
    for (int sign : {-1, 1}) {
        const std::size_t index = sign < 0 ? 2 : 3;
        const pcie_moe::Timings positive{1000, 1};
        const pcie_moe::Timings negative{1, 1000};
        double alpha = 0.5;
        for (int j = 0; j < 200; ++j) {
            CHECK(c.observe(index, w, alpha, sign > 0 ? positive : negative));
            const double next = c.decide(index, w).alpha_pi;
            CHECK(std::abs(next - alpha) <= 0.1 + 1e-15);
            CHECK((next - alpha) * sign >= 0.0);
            CHECK(std::abs(c.state(index).integral) <= 0.25 + 1e-15);
            alpha = next;
        }
        CHECK(alpha == (sign > 0 ? 1.0 : 0.0));
        CHECK(c.observe(index, w, alpha, sign > 0 ? negative : positive));
        NEAR(c.decide(index, w).alpha_pi, alpha - 0.1 * sign, 1e-15);
    }

    // A workload change releases a held output, still respecting the slew cap.
    CHECK(c.observe(4, w, 0.5, {10, 10}));
    CHECK(c.state(4).holding);
    NEAR(c.decide(4, {1, 4, 0, 100}).alpha_pi, 0.6, 1e-15);
    CHECK(c.decide(4, {}).alpha_pi == 0.0);
    CHECK(c.observe(4, {}, 0.0, {}));
    CHECK(!c.state(4).holding);
    CHECK(c.decide(4, w).alpha_pi == 0.5);
}
