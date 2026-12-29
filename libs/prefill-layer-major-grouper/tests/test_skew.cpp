#include "plan_checks.hpp"

#include <array>
#include <cmath>
#include <random>

int main() {
    using Planner = prefill::LoadBalancedBucketPlanner;
    std::array<prefill::Tile, Planner::max_tiles> tiles{};
    std::array<prefill::Worker, 8> workers{};
    test::Fixture hot({4096, 128, 1});
    std::fill(hot.ids.begin(), hot.ids.end(), 73);
    const auto single = hot.run();
    const auto whole = Planner::plan(single, workers, tiles, prefill::Tiling::whole_experts);
    CHECK(whole.status == prefill::Status::ok && whole.plan.imbalance() == 8.0);
    test::verify_plan(single, whole.plan);
    const auto split = Planner::plan(single, workers, tiles);
    CHECK(split.status == prefill::Status::ok && split.plan.imbalance() == 1.0);
    test::verify_plan(single, split.plan);
    for (const auto& w : workers) {
        CHECK(w.load == 512);
    }

    test::Fixture zipf({4096, 128, 6});
    std::mt19937 rng(77);
    std::vector<double> probabilities(zipf.shape.experts);
    for (std::size_t e = 0; e < probabilities.size(); ++e) {
        probabilities[e] = std::pow(1.0 + e, -1.3);
    }
    std::discrete_distribution<int> sample(probabilities.begin(), probabilities.end());
    for (std::size_t i = 0; i < zipf.ids.size(); ++i) {
        const auto end = zipf.ids.begin() + i;
        do {
            zipf.ids[i] = static_cast<std::uint16_t>(sample(rng));
        } while (std::find(end - i % 6, end, zipf.ids[i]) != end);
    }
    const auto b = zipf.run();
    for (const auto num_workers : {2u, 8u, 17u, 64u, 256u}) {
        std::vector<prefill::Worker> team(num_workers);
        const auto baseline = Planner::plan(b, team, tiles, prefill::Tiling::whole_experts);
        CHECK(baseline.status == prefill::Status::ok);
        CHECK(baseline.plan.tiles.size() == b.active_experts.size());
        test::verify_plan(b, baseline.plan);
        const auto previous = baseline.plan.imbalance();
        const auto result = Planner::plan(b, team, tiles);
        CHECK(result.status == prefill::Status::ok);
        test::verify_plan(b, result.plan);
        CHECK(result.plan.imbalance() <= 1.125);
        if (num_workers >= 8) {
            CHECK(result.plan.imbalance() < previous);
        }
    }
}
