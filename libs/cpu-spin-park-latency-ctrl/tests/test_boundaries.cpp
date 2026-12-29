#include "check.hpp"
#include "spin_park/controller.hpp"

#include <limits>
#include <stdexcept>

int main() {
    using Pool = spin_park::AdaptiveSpinParkController;
    using Policy = spin_park::SpinPolicy;
    using Error = std::invalid_argument;
    using Time = Policy::Clock::time_point;
    CHECK(test::throws<Error>([] { Pool pool(0); }));
    if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
        CHECK(test::throws<Error>([] { Pool pool(std::numeric_limits<std::size_t>::max()); }));
    }
    CHECK(test::throws<Error>([] { Pool pool(2, {100, 99}); }));
    CHECK(test::throws<Error>([] { Policy p({0, 1, -1.0}); }));
    CHECK(test::throws<Error>([] { Policy p({0, 1, std::numeric_limits<double>::infinity()}); }));
    CHECK(test::throws<Error>([] { Policy p({0, 1, std::numeric_limits<double>::quiet_NaN()}); }));

    Policy policy({0, 99, std::numeric_limits<double>::max()});
    CHECK(policy.observe(Time::min()) == 0);
    CHECK(policy.observe(Time::min()) == 0);
    CHECK(policy.observe(Time::max()) == 99);
    CHECK(test::throws<Error>([&] { policy.observe(Time{}); }));
    CHECK(policy.stats().samples == 2);
    policy.end_round();
    CHECK(policy.observe(Time{}) == 99);

    Pool pool(1, {0, 0, 0.0});
    CHECK(!pool.tpause_enabled());
    CHECK(pool.worker_count() == 1);
    pool.end_round();
    pool.end_round();
    pool.dispatch_and_wait(0, [](std::size_t) { CHECK(false); });
    CHECK(pool.arrival_stats().samples == 0);
    std::size_t value = 0;
    pool.dispatch_and_wait(3, [&](std::size_t i) { value = value * 10 + i + 1; });
    CHECK(value == 123);
    CHECK(pool.spin_budget_us() == 0);
    CHECK(test::eventually([&] { return pool.parked_workers() == 1; }));
}
