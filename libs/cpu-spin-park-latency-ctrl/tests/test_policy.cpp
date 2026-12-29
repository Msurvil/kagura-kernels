#include "check.hpp"
#include "spin_park/spin_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>

int main() {
    using namespace std::chrono_literals;
    using Policy = spin_park::SpinPolicy;
    Policy policy;
    auto now = Policy::Clock::time_point{};
    CHECK(policy.spin_budget_us() == 0);
    CHECK(policy.observe(now) == 500);
    CHECK(policy.observe(now += 501us) == 627);
    CHECK(policy.stats().ewma_dt_us == 501.0);
    CHECK(policy.observe(now += 2001us) == 2000);
    CHECK(policy.stats().ewma_dt_us == 876.0);
    policy.end_round();
    CHECK(policy.spin_budget_us() == 0);
    CHECK(policy.observe(now += 2h) == 2000);
    CHECK(policy.stats().samples == 2);
    CHECK(policy.stats().last_dt_us == 2001.0);

    // Replay a nonstationary trace, including repeated samples and outliers.
    Policy replay({0, 100000, 1.5});
    CHECK(replay.observe(now) == 0);
    std::array<int, Policy::window_size> reference{};
    double ewma = 0;
    for (std::size_t i = 0; i < 512; ++i) {
        const int dt = i % 19 == 0 ? 30000 : static_cast<int>((i * 53) % 901);
        reference[i % reference.size()] = dt;
        auto sorted = reference;
        const auto n = std::min(i + 1, sorted.size());
        std::sort(sorted.begin(), sorted.begin() + n);
        const auto p90 = sorted[n - 1 - n / 10];
        ewma = i == 0 ? dt : (3 * ewma + dt) / 4;
        const auto budget = replay.observe(now += std::chrono::microseconds(dt));
        CHECK(budget == static_cast<std::uint32_t>(std::ceil(1.5 * p90)));
        const auto stats = replay.stats();
        CHECK(stats.samples == n);
        CHECK(stats.p90_dt_us == p90);
        CHECK(stats.last_dt_us == dt);
        CHECK(std::abs(stats.ewma_dt_us - ewma) < 1e-9);
    }
}
