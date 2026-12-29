#include "check.hpp"
#include "spec_sim/optimizer.hpp"

#include <limits>

int main() {
    const spec_sim::VerifyLatency verify[]{{100}, {100, 5}};
    const spec_sim::DraftLatency draft[]{{40}, {25}, {15}, {5}, {1}};
    spec_sim::Hardware hw{{1050, 100, 50, 100, 150, 6}, verify, draft};
    const spec_sim::Model model(hw, {1.0});
    CHECK(model.baseline().allocation.target_slots == 9);
    CHECK(model.baseline().allocation.used_bytes == 1000);
    CHECK(model.allocate(0)->lost_target_slots == 0);
    CHECK(model.allocate(1)->lost_target_slots == 2);
    const auto boundary = model.allocate(2);
    CHECK(boundary && boundary->used_bytes == 1050);
    CHECK(boundary->target_slots == 6 && boundary->lost_target_slots == 3);
    CHECK(model.evaluate({1}, 2)->verify_us == 115);
    CHECK(!model.allocate(3));
    CHECK(!model.allocate(std::numeric_limits<std::size_t>::max()));
    CHECK(!model.evaluate({1}, 4));

    hw.memory.max_target_slots = 7;
    const spec_sim::Model capped(hw, {1.0});
    CHECK(capped.baseline().allocation.target_slots == 7);
    CHECK(capped.allocate(1)->lost_target_slots == 0);
    CHECK(capped.allocate(2)->lost_target_slots == 1);

    const spec_sim::Tree grid[]{{1}};
    hw.memory.draft_base_bytes = 951;
    const spec_sim::Model unfunded(hw, {1.0});
    CHECK(!unfunded.allocate(0));
    CHECK(spec_sim::optimize(unfunded, grid).best.tree.depth() == 0);

    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    hw.memory = {limit, 0, 0, 1, limit / 2 + 1};
    const spec_sim::Model extreme(hw, {1.0});
    CHECK(extreme.allocate(1)->used_bytes == limit);
    CHECK(!extreme.allocate(2));
    hw.memory = {limit, limit - 1, 2, 1, 1};
    CHECK(!spec_sim::Model(hw, {}).allocate(0));
}
