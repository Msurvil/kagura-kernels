#include "plan_checks.hpp"

#include <array>

int main() {
    using Planner = prefill::LoadBalancedBucketPlanner;
    test::Fixture f({20, 8, 1});
    f.ids = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 4, 4, 4, 6, 6, 6, 7, 7};
    const auto buckets = f.run();
    std::array<prefill::Tile, 5> tiles{};
    std::array<prefill::Worker, 3> team{};
    const auto [s, plan] = Planner::plan(buckets, team, tiles, prefill::Tiling::whole_experts);
    CHECK(s == prefill::Status::ok);
    test::verify_plan(buckets, plan);
    CHECK(plan.workers[0].load == 7 && plan.workers[1].load == 7 && plan.workers[2].load == 6);
    CHECK(plan.for_worker(0)[0].expert == 0);
    CHECK(plan.for_worker(1)[1].expert == 7);
    CHECK(plan.for_worker(2)[0].expert == 4 && plan.for_worker(2)[1].expert == 6);
    CHECK(plan.imbalance() == 1.05 && plan.wave_count() == 2);

    test::Fixture ties({256, 256, 1});
    for (std::uint16_t i = 0; i < 256; ++i) {
        ties.ids[i] = 255 - i;
    }
    const auto equal = ties.run();
    for (const auto num_workers : {1u, 3u, 64u, 256u}) {
        std::vector<prefill::Worker> workers(num_workers);
        std::vector<prefill::Tile> jobs(256);
        const auto result = Planner::plan(equal, workers, jobs);
        CHECK(result.status == prefill::Status::ok);
        test::verify_plan(equal, result.plan);
        const auto expected_jobs = jobs;
        const auto expected_workers = workers;
        CHECK(Planner::plan(equal, workers, jobs).status == prefill::Status::ok);
        CHECK(jobs == expected_jobs && workers == expected_workers);
        for (std::size_t i = 0; i < num_workers; ++i) {
            CHECK(result.plan.for_worker(i)[0].expert == i);
        }
    }
}
