#pragma once

#include "prefill/planner.hpp"
#include "support.hpp"

#include <algorithm>

namespace test {

inline void verify_plan(const prefill::Buckets& b, const prefill::Plan& plan) {
    std::vector<unsigned char> hits(b.shape.routes());
    std::size_t next = 0;
    std::size_t waves = 0;
    for (std::size_t id = 0; id < plan.workers.size(); ++id) {
        const auto& w = plan.workers[id];
        CHECK(w.first_tile == next);
        next += w.tile_count;
        CHECK(next <= plan.tiles.size());
        const auto queue = plan.for_worker(id);
        waves = std::max(waves, queue.size());
        std::size_t load = 0;
        for (const auto& task : queue) {
            CHECK(task.expert < b.shape.experts);
            CHECK(task.begin < task.end);
            CHECK(task.begin >= b.expert_offsets[task.expert]);
            CHECK(task.end <= b.expert_offsets[task.expert + 1]);
            for (auto p = task.begin; p < task.end; ++p) {
                CHECK(hits[p] == 0);
                hits[p] = 1;
            }
            load += task.size();
        }
        CHECK(w.load == load);
    }
    CHECK(next == plan.tiles.size() && waves == plan.wave_count());
    for (const auto hit : hits) {
        CHECK(hit == 1);
    }

    // Replay the assignment with a linear search for the first lightest worker.
    std::vector<prefill::Tile> jobs(plan.tiles.begin(), plan.tiles.end());
    std::sort(jobs.begin(), jobs.end(), [](const auto& x, const auto& y) {
        return x.size() == y.size() ? x.begin < y.begin : x.size() > y.size();
    });
    std::vector<std::uint32_t> loads(plan.workers.size());
    std::vector<std::size_t> positions(plan.workers.size());
    for (const auto& job : jobs) {
        const auto least = std::min_element(loads.begin(), loads.end());
        const auto id = static_cast<std::size_t>(least - loads.begin());
        CHECK(positions[id] < plan.for_worker(id).size());
        CHECK(plan.for_worker(id)[positions[id]] == job);
        ++positions[id];
        *least += job.size();
    }
}

} // namespace test
