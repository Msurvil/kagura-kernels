#include "mock.hpp"
#include "wsf/simulator.hpp"

#include <cmath>
#include <stdexcept>

using namespace wsf;

int main() {
    const auto empty = simulate({}, test::config);
    CHECK(empty.scans == 0 && empty.faults_prevented() == 0);
    CHECK(empty.global.tier2_hit_rate() == 0 && empty.fault_reduction_percent() == 0);

    constexpr SimulationStep trace[]{
        {0, 500, 1, 3},
        {4, 0, 3, 7, 1},
        {5, 0, 1, 9, 3, 2},
        {7, 199, 1, 15},
        {9, 0, 1, 3, 1, 1}
    };
    const auto result = simulate(trace, test::config);
    CHECK(result.scans == 3);
    CHECK(result.global.pages_evicted == 270 && result.targeted.pages_evicted == 131);
    CHECK(result.global.soft_faults == 19 && result.targeted.soft_faults == 5);
    CHECK(result.faults_prevented() == 14);
    CHECK(std::abs(result.fault_reduction_percent() - 1400.0 / 19.0) < 1e-12);
    CHECK(result.targeted.tier2_accesses == 13 && result.global.tier2_accesses == 13);
    CHECK(result.global.tier2_hits == 3 && result.targeted.tier2_hits == 13);
    CHECK(result.global.tier2_hit_rate() == 3.0 / 13.0);
    CHECK(result.targeted.tier2_hit_rate() == 1.0);

    constexpr SimulationStep reversed[]{{2, 0}, {1, 1000}};
    try {
        (void)simulate(reversed, test::config);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
}
