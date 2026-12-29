#include "check.hpp"
#include "spin_park/controller.hpp"

int main() {
    using namespace std::chrono_literals;
    using Pool = spin_park::AdaptiveSpinParkController;
    const auto noop = [](std::size_t) {};

    // A very long spin makes failure to cut the budget on idle observable.
    Pool pool(4, {5000000, 5000000, 1.0, true});
    CHECK(pool.spin_budget_us() == 0);
    CHECK(test::eventually([&] { return pool.parked_workers() == 4; }));
    pool.dispatch_and_wait(4, noop);
    CHECK(pool.spin_budget_us() == 5000000);
    pool.end_round();
    CHECK(pool.spin_budget_us() == 0);
    CHECK(test::eventually([&] { return pool.parked_workers() == 4; }));
    pool.dispatch_and_wait(4, noop);
    CHECK(pool.arrival_stats().samples == 0);
    pool.end_round();

    Pool adaptive(4);
    adaptive.dispatch_and_wait(1, noop);
    CHECK(adaptive.spin_budget_us() == 500);
    std::this_thread::sleep_for(3ms);
    adaptive.dispatch_and_wait(1, noop);
    CHECK(adaptive.arrival_stats().last_dt_us >= 2000);
    CHECK(adaptive.spin_budget_us() == 2000);
    CHECK(test::eventually([&] { return adaptive.parked_workers() == 4; }));
    adaptive.end_round();
    adaptive.dispatch_and_wait(1, noop);
    CHECK(adaptive.arrival_stats().samples == 1);
    CHECK(adaptive.spin_budget_us() == 2000);

    // Tear down both before thread entry and while polling after a dispatch.
    for (int i = 0; i < 32; ++i) {
        Pool temporary(2);
        if (i % 2) {
            temporary.dispatch_and_wait(1, noop);
        }
    }
}
