#include "reference.hpp"

using namespace test;

int main() {
    Planner planner;
    const ExpertId routes[]{1, 2, 3,  3, 4, 2,  5, 1, 4};
    const Batch batch{routes, 3, 3};
    const auto scan = planner.split(batch, 3, Algorithm::token_order);
    verify(batch, 3, Algorithm::token_order, scan);
    CHECK(scan.waves.size() == 3);
    CHECK(scan.fetches == 6);
    CHECK(scan.reloads() == 1);
    CHECK(scan.waves[0].assignments[2].tokens == 0b011);
    CHECK(!scan.waves[1].assignments[1].fetch);
    CHECK(scan.waves[1].assignments[1].slot == 1);
    CHECK(scan.waves[2].assignments[0].slot == 1);
    CHECK(scan.waves[2].assignments[1].slot == 0);

    const auto sorted = planner.split(batch, 3, Algorithm::frequency);
    verify(batch, 3, Algorithm::frequency, sorted);
    CHECK(sorted.waves.size() == 2);
    CHECK(sorted.waves[0].assignments[0].tokens == 0b101);
    CHECK(sorted.waves[0].assignments[1].expert == 2);
    CHECK(sorted.waves[1].assignments[0].expert == 4);
    CHECK(sorted.waves[1].assignments[1].expert == 5);

    const ExpertId shared[]{1, 2,  1, 3,  4, 5,  4, 6};
    const Batch graph{shared, 4, 2};
    const auto frequency = planner.split(graph, 2, Algorithm::frequency);
    CHECK(frequency.waves[0].assignments[1].expert == 4);
    const auto cover = planner.split(graph, 2);
    verify(graph, 2, Algorithm::set_cover, cover);
    CHECK(cover.waves[0].assignments[0].expert == 1);
    CHECK(cover.waves[0].assignments[1].expert == 2);
    CHECK(cover.waves[1].assignments[1].expert == 3);

    const ExpertId repeated[]{7, 4, 7, 4,  7, 7, 5, 4,  4, 4, 4, 4};
    const ExpertId hot[]{97, 4, 4};
    const Batch mixed{repeated, 3, 4, hot};
    for (const auto algorithm : algorithms) {
        const auto result = planner.split(mixed, 1, algorithm);
        verify(mixed, 1, algorithm, result);
        CHECK(result.pairs == 6);
        CHECK(result.resident.size() == 1);
        CHECK(result.resident[0].tokens == 0b111);
        CHECK(result.waves.size() == 2);
        CHECK(result.waves[0].assignments[0].tokens == 0b011);
    }
}
