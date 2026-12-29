#include "check.hpp"

#include <initializer_list>

using namespace vision_plan;

int main() {
    using namespace example;
    static_assert(max_ceiling_mib == 24576);
    static_assert(config.fixed.total_mib() == 19200);
    static_assert(config.resident_mib(text) == 24448);
    static_assert(image.total_mib() == 1348);

    for (const auto peak : {VisionPeak{}, VisionPeak{48, 80}}) {
        const auto plan = solve_eviction(config, text, peak);
        CHECK(plan.status.ok());
        CHECK(plan.needed_mib == 0 && plan.freed_mib == 0);
        CHECK(plan.kv_pages_to_offload == 0 && plan.dyn_slots_to_shrink == 0);
    }

    const auto mixed = solve_eviction(config, text, image);
    CHECK(mixed.status.ok());
    CHECK(mixed.needed_mib == 1220 && mixed.freed_mib == 1224);
    CHECK(mixed.kv_pages_to_offload == 1 && mixed.dyn_slots_to_shrink == 19);

    const auto just_over = solve_eviction(config, text, {129, 0});
    CHECK(just_over.status.ok());
    CHECK(just_over.needed_mib == 1 && just_over.freed_mib == 8);
    CHECK(just_over.kv_pages_to_offload == 1);
    CHECK(just_over.dyn_slots_to_shrink == 0);

    // At exactly 3328 MiB, both tiers must reach their floors.
    const auto tight = solve_eviction(config, text, {2048, 1280});
    CHECK(tight.status.ok());
    CHECK(tight.kv_pages_to_offload == 160 && tight.dyn_slots_to_shrink == 30);
    CHECK(tight.needed_mib == 3200 && tight.freed_mib == 3200);

    // Either tier alone would overshoot a 25 MiB deficit.
    const Config uneven{{}, 7, 11, 1, 1, 97};
    const auto precise = solve_eviction(uneven, {6, 5}, {12, 13});
    CHECK(precise.status.ok() && precise.freed_mib == 25);
    CHECK(precise.kv_pages_to_offload == 2 && precise.dyn_slots_to_shrink == 1);

    const Config tie{{}, 7, 11, 0, 0, 154};
    const auto preserve_kv = solve_eviction(tie, {11, 7}, {0, 77});
    CHECK(preserve_kv.status.ok() && preserve_kv.freed_mib == 77);
    CHECK(preserve_kv.kv_pages_to_offload == 0 && preserve_kv.dyn_slots_to_shrink == 7);
    const auto wide_page = solve_eviction({{}, 64, 8, 0, 0, 128}, {1, 8}, {64, 0});
    CHECK(wide_page.status.ok() && wide_page.freed_mib == 64);
    CHECK(wide_page.kv_pages_to_offload == 0 && wide_page.dyn_slots_to_shrink == 8);

    auto locked = config;
    locked.min_dyn_slots = text.dyn_slots;
    const auto pages = solve_eviction(locked, text, {256, 0});
    CHECK(pages.status.ok() && pages.kv_pages_to_offload == 16 && pages.dyn_slots_to_shrink == 0);
    locked.min_active_kv_pages = text.kv_pages;
    locked.min_dyn_slots = 0;
    const auto slots = solve_eviction(locked, text, {256, 1});
    CHECK(slots.status.ok() && slots.dyn_slots_to_shrink == 3 && slots.kv_pages_to_offload == 0);

    const Config tiny{{1, 0, 0, 0}, 1, 1, 0, 0, 1};
    CHECK(solve_eviction(tiny, {}, {}).status.ok());
    CHECK(solve_eviction(tiny, {}, {0, 1}).status.code == Error::VisionOverBudget);
}
