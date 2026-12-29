#include "check.hpp"

#include <limits>

using namespace vision_plan;

namespace {

EvictionPlan image_turn(DualWorkloadPlanner& planner, VisionPeak peak) {
    const auto plan = planner.begin_vision(peak);
    CHECK(plan.status.ok());
    CHECK(planner.activate_vision().ok());
    CHECK(planner.snapshot().total_mib() <= max_ceiling_mib);
    CHECK(planner.finish_vision().ok());
    CHECK(planner.snapshot().phase == Phase::PostVisionRegrow);
    return plan;
}

void hold(DualWorkloadPlanner& planner) {
    const auto turn = planner.text_turn();
    CHECK(turn.status.ok() && turn.kv_page_delta == 0 && turn.dyn_slot_delta == 0);
    CHECK(planner.snapshot().phase == Phase::PostVisionRegrow);
}

} // namespace

int main() {
    using namespace example;
    auto c = config;
    c.regrow_delay_turns = 2;
    auto result = DualWorkloadPlanner::create(c, text);
    CHECK(result.planner);
    auto& planner = *result.planner;
    CHECK(image_turn(planner, image).freed_mib == 1224);
    const auto reduced = planner.snapshot();
    for (unsigned i = 0; i < 500; ++i) {
        hold(planner);
        CHECK(planner.snapshot().delay_remaining == 1);
        const auto paused = planner.snapshot();
        CHECK(planner.begin_vision({4000, 0}).status.code == Error::VisionOverBudget);
        CHECK(planner.text_turn({0, 0}).status.code == Error::BelowFloor);
        CHECK(planner.snapshot() == paused);
        CHECK(planner.begin_vision({1536, 0}).status.ok());
        CHECK(planner.cancel_vision().ok());
        CHECK(planner.snapshot() == paused);
        hold(planner);
        CHECK(planner.snapshot().delay_remaining == 0);
        const auto next = image_turn(planner, i % 2 == 0 ? image : VisionPeak{512, 308});
        CHECK(next.freed_mib == 0);
        CHECK(planner.snapshot() == reduced);
    }

    // Peak increases are solved against the already reduced footprint.
    const auto larger = image_turn(planner, {1024, 512});
    CHECK(larger.needed_mib == 184 && larger.freed_mib == 184);
    CHECK(larger.kv_pages_to_offload == 7 && larger.dyn_slots_to_shrink == 2);
    hold(planner);
    hold(planner);
    const auto restore = planner.text_turn();
    CHECK(restore.status.ok() && restore.dyn_slot_delta == 21 && restore.kv_page_delta == 8);
    CHECK(planner.snapshot().phase == Phase::TextOnly && planner.snapshot().resident == text);

    // A changed target trims immediately, then restores only the latest demand.
    image_turn(planner, image);
    const auto change = planner.text_turn({288, 44});
    CHECK(change.status.ok() && change.kv_page_delta == -31 && change.dyn_slot_delta == 0);
    CHECK(planner.snapshot().resident == Residency{288, 23});
    CHECK(planner.snapshot().text_target == Residency{288, 44});
    hold(planner);
    const auto final = planner.text_turn();
    CHECK(final.status.ok() && final.kv_page_delta == 0 && final.dyn_slot_delta == 21);
    CHECK(planner.snapshot().resident == Residency{288, 44});

    c.regrow_delay_turns = 0;
    auto eager = DualWorkloadPlanner::create(c, text);
    CHECK(eager.planner);
    image_turn(*eager.planner, image);
    CHECK(eager.planner->text_turn().status.ok());
    CHECK(eager.planner->snapshot().resident == text);
    CHECK(eager.planner->snapshot().phase == Phase::TextOnly);

    c.regrow_delay_turns = std::numeric_limits<std::uint32_t>::max();
    auto patient = DualWorkloadPlanner::create(c, text);
    CHECK(patient.planner);
    image_turn(*patient.planner, image);
    hold(*patient.planner);
    CHECK(patient.planner->snapshot().delay_remaining == c.regrow_delay_turns - 1);
}
