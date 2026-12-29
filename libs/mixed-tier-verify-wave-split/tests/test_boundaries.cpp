#include "reference.hpp"

#include <limits>
#include <numeric>

using namespace test;

int main() {
    Planner planner;
    constexpr auto huge = (std::numeric_limits<std::size_t>::max)();
    constexpr auto high_id = (std::numeric_limits<ExpertId>::max)();
    std::array<ExpertId, 40> routes;
    std::iota(routes.begin(), routes.end(), 0u);
    const Batch defaults{routes};
    CHECK(defaults.tokens == 5);
    CHECK(planner.split({routes, 0, 8}, 22).status == Status::invalid_tokens);
    CHECK(planner.split({routes, 9, 8}, 22).status == Status::invalid_tokens);
    CHECK(planner.split({routes, huge, 8}, 22).status == Status::invalid_tokens);
    CHECK(planner.split({routes, 5, 0}, 22).status == Status::invalid_top_k);
    CHECK(planner.split({routes, 5, huge}, 22).status == Status::invalid_top_k);
    CHECK(planner.split({routes, 1, 40}, 22).status == Status::invalid_top_k);
    CHECK(planner.split({routes, 5, 7}, 22).status == Status::invalid_shape);
    CHECK(planner.split({{}, 1, 1}, 22).status == Status::invalid_shape);
    CHECK(planner.split(defaults, 0).status == Status::zero_slots);
    CHECK(planner.split(defaults, 1, static_cast<Algorithm>(99)).status == Status::invalid_algorithm);

    std::array<ExpertId, 256> all;
    std::iota(all.begin(), all.end(), high_id - 255);
    const Batch full{all, 8, 32};
    const Batch hit_only{all, 8, 32, all};
    for (const auto algorithm : algorithms) {
        const auto edge = planner.split(full, 1, algorithm);
        verify(full, 1, algorithm, edge);
        CHECK(edge.waves.size() == 256);
        const auto hits = planner.split(hit_only, 1, algorithm);
        verify(hit_only, 1, algorithm, hits);
        CHECK(hits.waves.empty());
        CHECK(hits.resident.size() == 256);
        for (const auto limit : std::array<std::size_t, 6>{20, 22, 23, 24, 40, huge}) {
            const auto result = planner.split(defaults, limit, algorithm);
            verify(defaults, limit, algorithm, result);
            CHECK(result.waves.size() == (limit < 40 ? 2u : 1u));
        }
    }

    Planner<65> wide;
    const Batch one{std::span(all).first(65), 1, 65};
    const auto split = wide.split(one, 12);
    verify(one, 12, Algorithm::set_cover, split);
    CHECK(split.waves.size() == 6);
    CHECK(split.waves.back().assignments.size() == 5);

    Planner<1> single;
    const ExpertId ids[]{0, high_id, 0, high_id, 0, high_id, 0, high_id};
    for (const auto algorithm : algorithms) {
        const Batch alternating{ids, 8, 1};
        const auto result = single.split(alternating, 1, algorithm);
        verify(alternating, 1, algorithm, result);
        CHECK(result.reloads() == (algorithm == Algorithm::token_order ? 6u : 0u));
    }
}
