#include "check.hpp"
#include "wddm/guard.hpp"

namespace test {

// Deliberately count individual releases and admissions. Values in this
// exhaustive domain fit in signed arithmetic, including negative free space.
wddm::Decision reference(wddm::GuardConfig c, wddm::Residency r, wddm::Residency target,
                         int free_bytes, int spill, int pending) {
    using namespace wddm;
    Actions a{};
    int space = free_bytes - pending;
    const int reserve = static_cast<int>(c.min_headroom_bytes);
    const int high = static_cast<int>(c.regrow_above_bytes);
    const int slot = static_cast<int>(c.dyn_slot_bytes);
    const int page = static_cast<int>(c.kv_page_bytes);
    const int draft = static_cast<int>(c.spec_draft_bytes);
    if (spill || space < reserve) {
        const int goal = (space > reserve ? space : reserve) + spill;
        while (space < goal && r.dyn_slots > c.min_dyn_slots) {
            space += slot;
            --r.dyn_slots;
            ++a.evict_dyn_expert_slots;
        }
        while (space < goal && r.kv_pages > c.min_kv_pages) {
            space += page;
            --r.kv_pages;
            ++a.offload_kv_pages;
        }
        if (space < goal && r.spec_draft) {
            space += draft;
            a.disable_spec_draft = true;
        }
        return {spill || space < goal || a.disable_spec_draft
                    ? PressureState::RedEmergency : PressureState::YellowTrim,
                a, space >= goal};
    }
    if (target.spec_draft && !r.spec_draft && space - draft >= high) {
        space -= draft;
        a.enable_spec_draft = true;
    }
    while (r.kv_pages < target.kv_pages && space - page >= high) {
        space -= page;
        ++r.kv_pages;
        ++a.reload_kv_pages;
    }
    while (r.dyn_slots < target.dyn_slots && space - slot >= high) {
        space -= slot;
        ++r.dyn_slots;
        ++a.restore_dyn_expert_slots;
    }
    return {PressureState::Green, a, true};
}

} // namespace test

int main() {
    using namespace wddm;
    constexpr GuardConfig config{.min_headroom_bytes = 23, .regrow_above_bytes = 42,
                                 .dyn_slot_bytes = 7, .kv_page_bytes = 3,
                                 .spec_draft_bytes = 17, .min_dyn_slots = 2,
                                 .min_kv_pages = 1};
    constexpr Residency target{5, 6, true};
    for (std::uint32_t slots = 0; slots <= 6; ++slots) {
        for (std::uint32_t pages = 0; pages <= 7; ++pages) {
            for (int draft = 0; draft <= 1; ++draft) {
                const Residency r{slots, pages, draft != 0};
                for (int free_bytes = 0; free_bytes <= 120; ++free_bytes) {
                    for (int spill = 0; spill <= 16; spill += 4) {
                        for (int pending = 0; pending <= 33; pending += 11) {
                            const auto expected = ::test::reference(config, r, target,
                                                                    free_bytes, spill, pending);
                            const VramBudget sample{512, 512 - static_cast<std::uint64_t>(free_bytes),
                                                    static_cast<std::uint64_t>(spill)};
                            WddmPressureGuard guard(config);
                            const auto actual = guard.step(sample, r, target,
                                                           static_cast<std::uint64_t>(pending));
                            CHECK(actual.actions == expected.actions);
                            CHECK(actual.can_proceed == expected.can_proceed);
                            CHECK(actual.state == expected.state);
                        }
                    }
                }
            }
        }
    }
}
