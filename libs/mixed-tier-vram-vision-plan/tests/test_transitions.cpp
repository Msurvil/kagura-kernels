#include "check.hpp"

using namespace vision_plan;

namespace {

void reject(Diagnostic status) {
    CHECK(status.code == Error::InvalidTransition);
    CHECK(status.shortfall_mib == 0);
}

} // namespace

int main() {
    using namespace example;
    auto result = DualWorkloadPlanner::create(config, text, image);
    CHECK(result.status.ok() && result.planner);
    auto& planner = *result.planner;
    const auto initial = planner.snapshot();
    CHECK(initial.phase == Phase::TextOnly && initial.total_mib() == 24448);
    CHECK(initial.resident == text && initial.text_target == text);
    reject(planner.activate_vision());
    reject(planner.cancel_vision());
    reject(planner.finish_vision());
    CHECK(planner.snapshot() == initial);

    const auto plan = planner.begin_vision(image);
    CHECK(plan.status.ok() && plan.freed_mib == 1224);
    const auto pending = planner.snapshot();
    CHECK(pending.phase == Phase::VisionPrefillShrink);
    CHECK(pending.resident == text && pending.total_mib() == initial.total_mib());
    CHECK(pending.active_vision_mib == 0);
    reject(planner.text_turn().status);
    reject(planner.begin_vision({}).status);
    reject(planner.finish_vision());
    CHECK(planner.snapshot() == pending);
    CHECK(planner.cancel_vision().ok());
    CHECK(planner.snapshot() == initial);

    CHECK(planner.begin_vision(image).status.ok());
    CHECK(planner.activate_vision().ok());
    const auto active = planner.snapshot();
    CHECK(active.phase == Phase::VisionActive);
    CHECK(active.resident == Residency{319, 23} && active.text_target == text);
    CHECK(active.resident_mib == 23224 && active.active_vision_mib == 1348);
    CHECK(active.total_mib() == 24572);
    reject(planner.activate_vision());
    reject(planner.begin_vision({1, 0}).status);
    reject(planner.cancel_vision());
    reject(planner.text_turn({180, 20}).status);
    CHECK(planner.snapshot() == active);

    CHECK(planner.finish_vision().ok());
    const auto post = planner.snapshot();
    CHECK(post.phase == Phase::PostVisionRegrow);
    CHECK(post.active_vision_mib == 0 && post.resident == active.resident);
    CHECK(post.total_mib() == active.resident_mib);
    reject(planner.finish_vision());
    reject(planner.activate_vision());
    reject(planner.cancel_vision());
    CHECK(planner.snapshot() == post);
    CHECK(planner.text_turn().status.ok());
    const auto growth = planner.text_turn();
    CHECK(growth.status.ok() && growth.dyn_slot_delta == 19 && growth.kv_page_delta == 1);
    CHECK(planner.snapshot() == initial);

    // A release in one tier funds growth in the other.
    const auto changed = planner.text_turn({400, 32});
    CHECK(changed.status.ok() && changed.kv_page_delta == 80 && changed.dyn_slot_delta == -10);
    CHECK(planner.snapshot().total_mib() == initial.total_mib());
    CHECK(planner.snapshot().text_target == Residency{400, 32});
    CHECK(planner.begin_vision({}).status.ok());
    CHECK(planner.activate_vision().ok());
    CHECK(planner.snapshot().phase == Phase::VisionActive);
    CHECK(planner.snapshot().total_mib() == initial.total_mib());
    CHECK(planner.finish_vision().ok());
}
