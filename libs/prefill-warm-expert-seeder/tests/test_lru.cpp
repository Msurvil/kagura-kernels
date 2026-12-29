#include "check.hpp"
#include "warm_seeder/replay.hpp"

#include <array>
#include <random>
#include <vector>

namespace ws = warm_seeder;

int main() {
    // Start with 1 ahead of 2. Accessing 2 saves it from the first eviction.
    const ws::WarmSeeder seeder(5, {{0, 2, {0}}});
    const ws::Histogram histogram(1, 5, 0, ws::Weighting::uniform());
    const std::array<ws::ExpertId, 8> ids{2, 0, 3, 2, 1, 2, 3, 1};
    const auto stats = ws::replay(seeder, histogram, {{1, 2}}, {1, ids}).weighted;
    CHECK(stats.misses == 4 && stats.cold_misses == 2);
    CHECK(stats.misses_by_step[2] == 1 && stats.misses_by_step[3] == 0);
    CHECK(stats.misses_by_step[4] == 1 && stats.misses_by_step[5] == 0);
    CHECK(stats.misses_by_step[6] == 1 && stats.misses_by_step[7] == 1);
    const std::array<ws::ExpertId, 3> order{3, 1, 2};
    const auto initial = ws::replay(seeder, histogram, {{1, 2}}, {1, order}).weighted;
    CHECK(initial.misses_by_step[1] == 0 && initial.misses == 2);
    CHECK(initial.cold_misses == 2); // Seed 2 was evicted before its first request.

    // A timestamp reference computes each expert's recency rank by counting
    // newer distinct experts, without maintaining a cache or performing evictions.
    const ws::WarmSeeder multi(7, {{0, 6, {6}}, {0, 6, {0}}, {0, 7, {}}});
    const ws::Histogram blank(3, 7, 0, ws::Weighting::uniform());
    std::mt19937 random(82);
    for (std::size_t budget = 0; budget <= 19; ++budget) {
        const auto seeds = multi.global(blank, budget);
        std::vector<ws::ExpertId> trace;
        int stamp[3][7]{};
        bool touched[3][7]{};
        for (std::size_t layer = 0; layer < 3; ++layer) {
            int priority = 7;
            for (auto id : seeds[layer]) {
                stamp[layer][id] = priority--;
            }
        }
        std::array<std::size_t, ws::replay_horizon> misses{};
        std::size_t first_misses = 0;
        int clock_value = 8;
        for (auto& count : misses) {
            for (std::size_t layer = 0; layer < 3; ++layer) {
                const auto base = random() % 7;
                for (unsigned rank = 0; rank < 3; ++rank) {
                    const auto id = static_cast<ws::ExpertId>((base + 3 * rank) % 7);
                    trace.push_back(id);
                    if ((layer == 0 && id == 6) || (layer == 1 && id == 0)) {
                        continue;
                    }
                    auto& last = stamp[layer][id];
                    std::size_t newer = 0;
                    for (auto time : stamp[layer]) {
                        newer += time > last;
                    }
                    if (!last || newer >= seeds[layer].size()) {
                        ++count;
                        first_misses += !touched[layer][id];
                    }
                    touched[layer][id] = true;
                    last = clock_value++;
                }
            }
        }
        const auto result = ws::replay(multi, blank, seeds, {3, trace});
        CHECK(result.weighted.misses_by_step == misses);
        CHECK(result.frequency.misses_by_step == misses);
        CHECK(result.weighted.cold_misses == first_misses);
    }
}
