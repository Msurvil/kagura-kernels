#include "support.hpp"
#include "prefill/planner.hpp"
#include "prefill/rows.hpp"

#include <algorithm>
#include <array>

int main() {
    test::Fixture empty({0, 128, 6});
    std::fill(empty.offsets.begin(), empty.offsets.end(), 99);
    empty.active.clear();
    const auto zero = empty.run();
    test::verify_group(empty, zero);
    std::span<float> none;
    CHECK(prefill::gather(zero, 64, none, none) == prefill::Status::ok);
    CHECK(prefill::scatter_add(zero, 64, none, none) == prefill::Status::ok);
    CHECK(prefill::restore_slots(zero, 64, none, none) == prefill::Status::ok);
    std::array<prefill::Worker, 4> workers{};
    workers[2].load = 99;
    const auto [status, plan] = prefill::LoadBalancedBucketPlanner::plan(zero, workers, {});
    CHECK(status == prefill::Status::ok && plan.tiles.empty());
    CHECK(plan.imbalance() == 1.0 && plan.wave_count() == 0);
    for (const auto& w : plan.workers) {
        CHECK(w.load == 0 && w.tile_count == 0);
    }

    test::Fixture one({1, 8, 1});
    one.ids[0] = 7;
    one.weights[0] = 0.5f;
    const auto single = one.run();
    test::verify_group(one, single);
    std::array<float, 1> token{8.0f}, grouped{};
    CHECK(prefill::gather(single, 1, token, grouped) == prefill::Status::ok);
    CHECK(prefill::scatter_add(single, 1, grouped, token) == prefill::Status::ok);
    CHECK(token[0] == 12.0f);

    test::Fixture hot({4096, 256, 1});
    std::fill(hot.ids.begin(), hot.ids.end(), 255);
    hot.active.resize(1);
    const auto all = hot.run();
    test::verify_group(hot, all);
    CHECK(all.bucket_len(255) == 4096 && all.active_experts.size() == 1);

    test::Fixture limit({4096, 256, 256});
    for (std::size_t i = 0; i < limit.ids.size(); ++i) {
        limit.ids[i] = static_cast<std::uint16_t>(255 - i % 256);
    }
    const auto full = limit.run();
    test::verify_group(limit, full);
    CHECK(full.active_experts.size() == 256 && full.slot_ranks.front() == 255);
    CHECK(full.expert_offsets.back() == 1048576);

    // Duplicate slots can push even one bucket past the 16-bit boundary.
    std::fill(limit.ids.begin(), limit.ids.end(), 255);
    const auto repeated = limit.run();
    test::verify_group(limit, repeated);
    CHECK(repeated.bucket_len(255) == 1048576);
    std::array<prefill::Tile, 32> tiles{};
    const auto result = prefill::LoadBalancedBucketPlanner::plan(repeated, workers, tiles);
    CHECK(result.status == prefill::Status::ok && result.plan.imbalance() == 1.0);
    CHECK(workers.front().load == 262144 && result.plan.tiles.back().end == 1048576);
}
