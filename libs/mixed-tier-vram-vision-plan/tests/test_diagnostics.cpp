#include "check.hpp"

#include <cstdint>
#include <limits>

using namespace vision_plan;

namespace {

void expect_failure(Config config, Residency text, VisionPeak peak,
                    Error code, std::uint64_t missing) {
    const auto result = DualWorkloadPlanner::create(config, text, peak);
    CHECK(!result.planner);
    CHECK(result.status.code == code && result.status.shortfall_mib == missing);
    const auto plan = solve_eviction(config, text, peak);
    CHECK(plan.status.code == code && plan.status.shortfall_mib == missing);
    CHECK(plan.kv_pages_to_offload == 0 && plan.dyn_slots_to_shrink == 0);
    CHECK(plan.needed_mib == 0 && plan.freed_mib == 0);
}

} // namespace

int main() {
    using namespace example;
    auto c = config;
    c.hard_ceiling_mib = 0;
    expect_failure(c, text, {}, Error::InvalidCeiling, 0);
    c.hard_ceiling_mib = max_ceiling_mib + 1;
    expect_failure(c, text, {}, Error::InvalidCeiling, 0);
    c = config;
    c.kv_page_mib = 0;
    expect_failure(c, text, {}, Error::InvalidUnitSize, 0);
    c = config;
    c.dyn_slot_mib = 0;
    expect_failure(c, text, {}, Error::InvalidUnitSize, 0);

    c = config;
    c.hard_ceiling_mib = 19199;
    expect_failure(c, text, {}, Error::StaticOverBudget, 1);
    c.hard_ceiling_mib = 21000;
    expect_failure(c, text, {}, Error::FloorsOverBudget, 248);
    expect_failure(config, {159, 11}, {}, Error::BelowFloor, 72);
    expect_failure(config, {159, 40}, {}, Error::BelowFloor, 8);
    expect_failure(config, {320, 45}, {}, Error::TextOverBudget, 64);
    expect_failure(config, text, {2048, 1281}, Error::VisionOverBudget, 1);

    constexpr auto high = std::numeric_limits<std::uint32_t>::max();
    constexpr auto unit = std::numeric_limits<std::uint16_t>::max();
    constexpr auto twice = std::uint64_t{2} * high;
    expect_failure(config, text, {high, high}, Error::VisionOverBudget, twice - 3328);
    c = {{high, high, high, high}, 1, 1};
    expect_failure(c, {}, {}, Error::StaticOverBudget, 2 * twice - max_ceiling_mib);
    c = {{}, unit, unit};
    expect_failure(c, {high, high}, {}, Error::TextOverBudget, twice * unit - max_ceiling_mib);
    c.min_dyn_slots = high;
    c.min_active_kv_pages = high;
    expect_failure(c, {high, high}, {}, Error::FloorsOverBudget, twice * unit - max_ceiling_mib);

    auto result = DualWorkloadPlanner::create(config, text, {2048, 1280});
    CHECK(result.planner);
    auto& planner = *result.planner;
    const auto initial = planner.snapshot();
    const auto denied = planner.begin_vision({2048, 1317});
    CHECK(denied.status.code == Error::VisionOverBudget && denied.status.shortfall_mib == 37);
    CHECK(planner.snapshot() == initial);
    const auto bad_text = planner.text_turn({320, 45});
    CHECK(bad_text.status.code == Error::TextOverBudget && bad_text.status.shortfall_mib == 64);
    CHECK(bad_text.kv_page_delta == 0 && bad_text.dyn_slot_delta == 0);
    CHECK(planner.snapshot() == initial);
    CHECK(planner.begin_vision({3328, 0}).status.ok());
    CHECK(planner.activate_vision().ok());
    CHECK(planner.snapshot().total_mib() == max_ceiling_mib);
}
