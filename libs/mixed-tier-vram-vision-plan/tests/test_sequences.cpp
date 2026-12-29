#include "oracle.hpp"

#include <algorithm>
#include <random>

using namespace vision_plan;

namespace {

class Trace {
public:
    explicit Trace(std::uint32_t seed) : engine_(seed) {}

    std::uint32_t up_to(std::uint32_t upper) {
        return static_cast<std::uint32_t>(engine_()) % (upper + 1);
    }

    VisionPeak peak(std::uint32_t maximum) {
        std::uint32_t sum{};
        switch (up_to(6)) {
        case 0: sum = maximum + 1; break;
        case 1: sum = maximum; break;
        case 2: sum = up_to(maximum); break;
        case 3: break;
        default: sum = 820 + up_to(716); break;
        }
        const auto weights = up_to(sum);
        return {weights, sum - weights};
    }

private:
    std::mt19937 engine_;
};

void check_state(const Config& c, const DualWorkloadPlanner& planner, Phase phase,
                 Residency resident, Residency target, std::uint32_t delay, VisionPeak active = {}) {
    const auto state = planner.snapshot();
    CHECK(state.phase == phase && state.delay_remaining == delay);
    CHECK(state.resident == resident && state.text_target == target);
    CHECK(resident.kv_pages >= c.min_active_kv_pages && resident.dyn_slots >= c.min_dyn_slots);
    CHECK(resident.kv_pages <= target.kv_pages && resident.dyn_slots <= target.dyn_slots);
    CHECK(state.resident_mib == oracle::charge(c, resident));
    CHECK(state.active_vision_mib == active.total_mib());
    CHECK(state.total_mib() == oracle::charge(c, resident, active));
    CHECK(state.total_mib() <= c.hard_ceiling_mib && state.total_mib() <= max_ceiling_mib);
}

} // namespace

int main() {
    unsigned admitted = 0;
    unsigned rejected = 0;
    unsigned restored = 0;
    for (std::uint32_t seed = 0; seed < 2048; ++seed) {
        Trace trace(0x8273b30fu + seed);
        Config c{};
        c.kv_page_mib = static_cast<std::uint16_t>(1 + trace.up_to(31));
        c.dyn_slot_mib = static_cast<std::uint16_t>(16 + trace.up_to(112));
        c.min_active_kv_pages = trace.up_to(16);
        c.min_dyn_slots = trace.up_to(8);
        c.regrow_delay_turns = trace.up_to(4);
        c.hard_ceiling_mib = seed % 4 == 0 ? 16384 : max_ceiling_mib;
        const Residency floors{c.min_active_kv_pages, c.min_dyn_slots};
        const auto extra_pages = trace.up_to(48);
        const auto extra_slots = trace.up_to(32);
        const Residency full{floors.kv_pages + extra_pages, floors.dyn_slots + extra_slots};
        const auto elastic = static_cast<std::uint32_t>(oracle::charge(c, full));
        c.fixed = {c.hard_ceiling_mib - elastic - trace.up_to(512) - 5120, 3072, 768, 1280};
        const auto maximum = c.hard_ceiling_mib - static_cast<std::uint32_t>(oracle::charge(c, floors));
        auto result = DualWorkloadPlanner::create(c, full);
        CHECK(result.planner);
        auto& planner = *result.planner;
        auto resident = full;
        auto target = full;
        auto phase = Phase::TextOnly;
        std::uint32_t delay = 0;
        check_state(c, planner, phase, resident, target, delay);

        for (int turn = 0; turn < 96; ++turn) {
            if (trace.up_to(99) < 42) {
                const auto peak = trace.peak(maximum);
                const auto plan = planner.begin_vision(peak);
                oracle::verify(c, resident, peak, plan);
                if (!plan.status.ok()) {
                    ++rejected;
                    check_state(c, planner, phase, resident, target, delay);
                    continue;
                }
                check_state(c, planner, Phase::VisionPrefillShrink, resident, target, delay);
                if (trace.up_to(19) == 0) {
                    CHECK(planner.cancel_vision().ok());
                    check_state(c, planner, phase, resident, target, delay);
                    continue;
                }
                resident.kv_pages -= plan.kv_pages_to_offload;
                resident.dyn_slots -= plan.dyn_slots_to_shrink;
                CHECK(planner.activate_vision().ok());
                check_state(c, planner, Phase::VisionActive, resident, target, 0, peak);
                ++admitted;
                CHECK(planner.finish_vision().ok());
                phase = Phase::PostVisionRegrow;
                delay = c.regrow_delay_turns;
            } else {
                const auto previous = resident;
                if (trace.up_to(3) == 0) {
                    target = {floors.kv_pages + trace.up_to(extra_pages),
                              floors.dyn_slots + trace.up_to(extra_slots)};
                }
                const auto plan = planner.text_turn(target);
                CHECK(plan.status.ok());
                if (delay == 0) {
                    if (phase == Phase::PostVisionRegrow && resident != target) {
                        ++restored;
                    }
                    resident = target;
                    phase = Phase::TextOnly;
                } else {
                    --delay;
                    resident.kv_pages = std::min(resident.kv_pages, target.kv_pages);
                    resident.dyn_slots = std::min(resident.dyn_slots, target.dyn_slots);
                }
                CHECK(std::int64_t{previous.kv_pages} + plan.kv_page_delta == resident.kv_pages);
                CHECK(std::int64_t{previous.dyn_slots} + plan.dyn_slot_delta == resident.dyn_slots);
            }
            check_state(c, planner, phase, resident, target, delay);
        }
    }
    CHECK(admitted > 40000 && rejected > 10000 && restored > 5000);
}
