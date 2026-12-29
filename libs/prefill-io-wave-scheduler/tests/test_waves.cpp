#include "support.hpp"

#include <array>

int main() {
    using namespace prefill_io;
    const std::array<Expert, 6> cold{{
        {6, 6}, {4, 4}, {3, 3}, {5, 5}, {2, 2}, {6, 6}
    }};
    WaveScheduler plan(cold.size());
    CHECK(plan.plan(cold, {10, 2}) == Status::Ok);
    constexpr std::array<ReadWave, 4> expected{{
        {0, 2, 0, 10}, {2, 1, 1, 3}, {3, 2, 2, 7}, {5, 1, 4, 6}
    }};
    CHECK(plan.waves().size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& wave = plan.waves()[i];
        CHECK(wave.first == expected[i].first);
        CHECK(wave.count == expected[i].count);
        CHECK(wave.after_copies == expected[i].after_copies);
        CHECK(wave.bytes == expected[i].bytes);
    }

    TimelineEvaluator sim(cold.size());
    constexpr Timing timing{2, 100, 200};
    CHECK(sim.evaluate(plan, timing, Policy::Waves) == Status::Ok);
    CHECK(sim.metrics().peak_qd == 2);
    CHECK(sim.metrics().peak_staging_bytes == 10);
    // One read finishes at 40 ns. Its staging buffer is still occupied.
    CHECK(sim.timeline()[2].read_start_ns == 90);
    CHECK(sim.timeline()[2].read_start_ns == sim.timeline()[0].h2d_end_ns);
    CHECK(sim.timeline()[5].read_start_ns == sim.timeline()[3].h2d_end_ns);

    CHECK(plan.plan(cold, {26, 2}) == Status::Ok);
    CHECK(plan.waves().size() == 3);
    for (const auto& wave : plan.waves()) {
        CHECK(wave.after_copies == 0 && wave.count == 2);
    }
    CHECK(sim.evaluate(plan, timing, Policy::Waves) == Status::Ok);
    // A free slot gets refilled before the oldest request completes.
    CHECK(sim.timeline()[2].read_start_ns == 40);
    CHECK(sim.timeline()[3].read_start_ns == 60);
    CHECK(sim.timeline()[4].read_start_ns == 70);
    CHECK(sim.metrics().peak_qd == 2);
    CHECK(sim.metrics().peak_staging_bytes == 20);
}
