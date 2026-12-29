#include "check.hpp"

#include <pcie_moe/balancer.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace {

double cost(pcie_moe::Workload w, pcie_moe::Rates rates, double alpha) {
    const double cpu = alpha * w.ram_hits;
    const double copy = (1.0 - alpha) * w.ram_hits + w.nvme_misses;
    return std::max({cpu / rates.cpu_moe_gbps, copy / rates.pcie_gbps,
                     (copy + w.vram_hits) / rates.gpu_compute_gbps});
}

} // namespace

int main() {
    const pcie_moe::Rates rates{30.0, 10.0, 90.0};
    NEAR(pcie_moe::feed_forward({8, 0, 0, 128}, rates), 0.25, 1e-15);
    NEAR(pcie_moe::feed_forward({8, 2, 0, 128}, rates), 0.3125, 1e-15);
    NEAR(pcie_moe::feed_forward({8, 2, 30, 128}, rates), 0.5, 1e-15);
    CHECK(pcie_moe::feed_forward({2, 9, 0, 128}, rates) == 1.0);
    CHECK(pcie_moe::feed_forward({0, 1, 2, 128}, rates) == 0.0);
    CHECK(pcie_moe::feed_forward({8, 1, 2, 0}, rates) == 0.0);

    // Compare against a direct sweep of the max of all three service times.
    constexpr auto max_count = std::numeric_limits<std::uint32_t>::max();
    constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max();
    constexpr std::array<pcie_moe::Rates, 4> cases{{
        {1.0, 1.0, 1.0}, {24.0, 16.0, 128.0}, {20.0, 35.0, 18.0}, {3.0, 0.5, 1.0}}};
    for (const auto r : cases) {
        for (const auto ram : {1U, 3U, 17U, max_count}) {
            for (const auto disk : {0U, 2U, max_count}) {
                for (const auto local : {0U, 7U, max_count}) {
                    const pcie_moe::Workload work{ram, disk, local, max_bytes};
                    const double alpha = pcie_moe::feed_forward(work, r);
                    CHECK(alpha >= 0.0 && alpha <= 1.0);
                    CHECK(alpha == pcie_moe::feed_forward({ram, disk, local, 1}, r));
                    const double analytical = ::cost(work, r, alpha);
                    for (int step = 0; step <= 1024; ++step) {
                        CHECK(analytical <= ::cost(work, r, step / 1024.0) * (1.0 + 1e-14));
                    }
                }
            }
        }
    }
}
