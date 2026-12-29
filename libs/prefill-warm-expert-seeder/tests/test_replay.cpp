#include "check.hpp"
#include "warm_seeder/replay.hpp"

#include <array>
#include <vector>

namespace ws = warm_seeder;

int main() {
    ws::Histogram histogram(1, 6, 10, ws::Weighting::exponential(1));
    const ws::WarmSeeder seeder(6, {{1, 2, {0}}});
    for (std::size_t pos = 0; pos < 10; ++pos) {
        test::add(histogram, 0, pos, pos < 3 ? 1 : (pos < 9 ? 3 : 4));
    }
    const auto plan = seeder.global(histogram, 2);
    CHECK(plan == ws::SeedPlan{{4, 3}});
    std::vector<ws::ExpertId> ids;
    for (unsigned step = 0; step < 40; ++step) {
        ids.push_back(0);
        ids.push_back(step >= 32 ? 5 : (step % 2 == 0 ? 4 : 3));
    }
    const auto report = ws::replay(seeder, histogram, plan, {2, ids});
    CHECK(report.cold.steps == 32 && report.cold.requests == 64);
    CHECK(report.cold.misses == 2 && report.cold.cold_misses == 2);
    CHECK(report.cold.misses_by_step[0] == 1 && report.cold.misses_by_step[1] == 1);
    CHECK(report.cold.steps_to_steady == 2);
    CHECK(report.frequency.misses == 1 && report.frequency.cold_misses == 1);
    CHECK(report.frequency.misses_by_step[0] == 1 && report.frequency.steps_to_steady == 1);
    CHECK(report.weighted.misses == 0 && report.weighted.cold_misses == 0);
    CHECK(report.weighted.steps_to_steady == 0);
    CHECK(report.weighted.hit_rate() == 1);
    CHECK(report.cold.hit_rate() == 62.0 / 64);
    CHECK(report.frequency.hit_rate() == 63.0 / 64);

    const std::array<ws::ExpertId, 6> short_ids{0, 4, 0, 3, 0, 4};
    const auto short_run = ws::replay(seeder, histogram, plan, {2, short_ids});
    CHECK(short_run.weighted.steps == 3 && !short_run.weighted.steps_to_steady);
    const auto relaxed = ws::replay(seeder, histogram, plan, {2, short_ids}, {0.5, 3});
    CHECK(relaxed.cold.steps_to_steady == 0);
    const auto empty = ws::replay(seeder, histogram, plan, {2, {}});
    CHECK(empty.weighted.requests == 0 && empty.weighted.hit_rate() == 0);
    CHECK(!empty.cold.steps_to_steady && empty.frequency.steps == 0);

    const ws::WarmSeeder none(6, {{0, 0, {0}}});
    const auto zero = ws::replay(none, histogram, {{}}, {2, ids});
    CHECK(zero.cold.cold_misses == 2 && zero.cold.misses == 32);
    CHECK(zero.frequency.hit_rate() == 0.5 && zero.weighted.hit_rate() == 0.5);
    CHECK(!zero.cold.steps_to_steady);
}
