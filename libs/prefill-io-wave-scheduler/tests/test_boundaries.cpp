#include "support.hpp"

#include <array>
#include <limits>

int main() {
    using namespace prefill_io;
    constexpr Timing timing{1, 3000, 600, 1, 0};
    constexpr auto max32 = std::numeric_limits<std::uint32_t>::max();
    constexpr auto max64 = std::numeric_limits<std::uint64_t>::max();
    WaveScheduler plan(3);
    TimelineEvaluator sim(3);
    CHECK(sim.evaluate(plan, timing, Policy::Waves) == Status::NoPlan);
    WaveScheduler zero(0);
    TimelineEvaluator empty(0);
    CHECK(zero.plan({}, {}) == Status::Ok);
    CHECK(empty.evaluate(zero, timing, Policy::Waves) == Status::Ok);
    CHECK(empty.metrics() == Metrics{});
    CHECK(empty.metrics().gpu_idle_percent() == 0.0);

    std::array<Expert, 1> one{{{1, 1}}};
    CHECK(zero.plan(one, {1, 1}) == Status::CapacityExceeded);
    CHECK(plan.plan(one, {1, 1}) == Status::Ok);
    CHECK(empty.evaluate(plan, timing, Policy::Waves) == Status::CapacityExceeded);
    CHECK(sim.evaluate(plan, timing, Policy::Waves) == Status::Ok);
    CHECK(sim.timeline()[0] == ExpertTimes{0, 2, 2, 4, 4, 5});
    CHECK(plan.plan(one, {1, 0}) == Status::NoReadSlots);
    CHECK(plan.compute_order().empty() && plan.cold_order().empty());
    CHECK(plan.waves().empty() && plan.experts().empty());
    CHECK(sim.evaluate(plan, timing, Policy::Waves) == Status::NoReadSlots);
    CHECK(sim.timeline().empty() && sim.metrics() == Metrics{});
    CHECK(plan.plan(one, {0, 1}) == Status::StagingTooSmall);
    one[0].bytes = 0;
    CHECK(plan.plan(one, {1, 1}) == Status::EmptyFootprint);
    one[0] = {1, 99, false, true};
    CHECK(plan.plan(one, {}) == Status::Ok);
    CHECK(sim.evaluate(plan, {0, 1, 1}, Policy::Waves) == Status::InvalidTiming);
    CHECK(sim.evaluate(plan, {1, 0, 1}, Policy::Waves) == Status::InvalidTiming);
    CHECK(sim.evaluate(plan, {1, 1, 0}, Policy::Waves) == Status::InvalidTiming);
    CHECK(sim.evaluate(plan, timing, Policy::Waves) == Status::Ok);
    CHECK(sim.metrics() == Metrics{166, 1, 0, 0});

    const std::array<Expert, 3> huge{{{1, max64 - 1}, {1, 1}, {1, 1}}};
    CHECK(plan.plan(huge, {max64 - 2, 3}) == Status::StagingTooSmall);
    CHECK(plan.plan(huge, {max64, 3}) == Status::Ok);
    CHECK(plan.waves().size() == 2 && plan.waves()[1].after_copies == 1);
    CHECK(sim.evaluate(plan, {1, max32, max32}, Policy::Waves) == Status::Ok);
    CHECK(sim.metrics().peak_staging_bytes == max64);
    CHECK(sim.evaluate(plan, {1, 1, 1}, Policy::Waves) == Status::TimeOverflow);
    CHECK(sim.timeline().empty() && sim.metrics() == Metrics{});
    one[0] = {1, max64, false, true};
    CHECK(plan.plan(one, {}) == Status::Ok);
    CHECK(sim.evaluate(plan, {1, 1, 1000}, Policy::Sequential) == Status::TimeOverflow);
    const std::array<Expert, 2> busy{{{max32, 1, true}, {max32, 1, true}}};
    CHECK(plan.plan(busy, {}) == Status::Ok);
    CHECK(sim.evaluate(plan, {max32, 1, 1}, Policy::Waves) == Status::TimeOverflow);
    CHECK(plan.plan(std::span(busy).first(1), {}) == Status::Ok);
    CHECK(sim.evaluate(plan, {max32, 1, 1}, Policy::Waves) == Status::Ok);
    CHECK(sim.metrics().makespan_ns == static_cast<std::uint64_t>(max32) * max32);
}
