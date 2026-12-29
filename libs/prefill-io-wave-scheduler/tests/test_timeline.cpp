#include "support.hpp"

#include <array>
#include <cmath>

int main() {
    using namespace prefill_io;
    constexpr std::array<Expert, 6> layer{{
        {1, 6}, {4, 2, false, true}, {10, 4, true}, {4, 4}, {}, {2, 2}
    }};
    constexpr Timing timing{10, 100, 200, 5, 2};
    WaveScheduler plan(layer.size());
    TimelineEvaluator sim(layer.size());
    CHECK(plan.plan(layer, {8, 2}) == Status::Ok);
    CHECK(sim.evaluate(plan, timing, Policy::Sequential) == Status::Ok);
    const auto serial = sim.metrics();
    CHECK(serial == Metrics{423, 210, 6, 1});
    CHECK(std::abs(serial.makespan_ms() - 0.000423) < 1e-15);
    CHECK(std::abs(serial.gpu_idle_percent() - 100.0 * 213 / 423) < 1e-12);
    CHECK(sim.timeline()[0] == ExpertTimes{0, 65, 65, 97, 97, 107});
    CHECK(sim.timeline()[5] == ExpertTimes{366, 391, 391, 403, 403, 423});
    CHECK(sim.evaluate(plan, timing, Policy::IdPrefetch) == Status::Ok);
    CHECK(sim.metrics() == Metrics{309, 210, 6, 2});
    CHECK(sim.evaluate(plan, timing, Policy::Waves) == Status::Ok);
    const auto times = sim.timeline();
    CHECK(times[2] == ExpertTimes{0, 0, 0, 0, 0, 100});
    CHECK(times[1] == ExpertTimes{0, 0, 0, 12, 100, 140});
    CHECK(times[3] == ExpertTimes{0, 45, 45, 67, 140, 180});
    CHECK(times[5] == ExpertTimes{0, 25, 67, 79, 180, 200});
    CHECK(times[0] == ExpertTimes{67, 132, 132, 164, 200, 210});
    CHECK(times[4] == ExpertTimes{});
    CHECK(sim.metrics() == Metrics{210, 210, 8, 2});
    CHECK(sim.metrics().gpu_idle_percent() == 0.0);

    // At depth one, computing the heavy expert first hides the second read.
    constexpr std::array<Expert, 2> pair{{{1, 10}, {20, 10}}};
    CHECK(plan.plan(pair, {20, 1}) == Status::Ok);
    CHECK(sim.evaluate(plan, timing, Policy::IdPrefetch) == Status::Ok);
    CHECK(sim.metrics().makespan_ns == 462);
    CHECK(sim.evaluate(plan, timing, Policy::Waves) == Status::Ok);
    CHECK(sim.metrics().makespan_ns == 367);
}
