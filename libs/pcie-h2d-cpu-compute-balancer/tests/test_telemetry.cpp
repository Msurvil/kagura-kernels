#include "check.hpp"

#include <pcie_moe/balancer.hpp>

int main() {
    const pcie_moe::Workload w{8, 2, 1, 100};
    const pcie_moe::Rates r{10.0, 20.0, 30.0};
    pcie_moe::SplitBalancer c(r, {0.25});
    // A quarter on CPU gives 200 CPU, 800 H2D and 900 GPU bytes.
    const pcie_moe::Timings t{80, 50, 40, 20, 15};
    CHECK(c.observe(39, w, 0.25, t));
    const auto& s = c.state(39);
    CHECK(s.slack_ns == 30.0);
    CHECK(s.last_alpha == 0.25);
    CHECK(s.last_work == w);
    CHECK(s.rates.pcie_gbps == 12.5);
    CHECK(s.rates.cpu_moe_gbps == 17.5);
    CHECK(s.rates.gpu_compute_gbps == 37.5);
    CHECK(c.observe(39, w, 0.25, t));
    CHECK(s.rates.pcie_gbps == 14.375);
    CHECK(s.rates.cpu_moe_gbps == 15.625);
    CHECK(s.rates.gpu_compute_gbps == 43.125);

    // Each resource can independently be unobserved or have no work.
    CHECK(c.observe(39, w, 0.0, {20, 60, 0, 10, 0}));
    CHECK(s.rates.pcie_gbps == 14.375);
    CHECK(s.rates.cpu_moe_gbps == 15.625);
    CHECK(s.rates.gpu_compute_gbps == 43.125);
    CHECK(s.slack_ns == -40.0);
    CHECK(c.observe(39, {0, 2, 1, 100}, 0.0, {40, 0, 10, 0, 3}));
    CHECK(s.rates.pcie_gbps == 15.78125);
    CHECK(s.rates.cpu_moe_gbps == 15.625);
    CHECK(s.rates.gpu_compute_gbps == 57.34375);
    CHECK(s.integral == 0.0);
    for (std::size_t i = 0; i < 39; ++i) {
        CHECK(c.state(i).rates.pcie_gbps == r.pcie_gbps);
        CHECK(c.state(i).rates.cpu_moe_gbps == r.cpu_moe_gbps);
        CHECK(c.state(i).rates.gpu_compute_gbps == r.gpu_compute_gbps);
        CHECK(c.state(i).slack_ns == 0.0);
        CHECK(c.decide(i, w).alpha_pi == c.decide(i, w).alpha_ff);
    }
}
