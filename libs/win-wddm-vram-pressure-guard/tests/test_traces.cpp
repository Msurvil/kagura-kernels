#include "check.hpp"
#include "../bench/workload.hpp"

namespace test {

void run_trace(std::uint32_t seed, bool abrupt) {
    using namespace wddm;
    const auto trace = workload::generate(seed, abrupt);
    auto config = workload::config;
    if (abrupt) {
        config.min_headroom_bytes = 1024 * MiB;
    }
    WddmPressureGuard guard(config);
    ReplayBudgetSource before(trace.frames);
    ReplayBudgetSource after(trace.frames);
    ReplayBudgetSource unguarded(trace.frames);
    auto live = workload::initial;
    auto target = live;
    bool baseline_spilled = false;
    bool evicted = false;
    bool restored = false;
    bool offloaded = false;
    for (std::size_t i = 0; i < workload::epochs; ++i) {
        const auto& frame = trace.frames[i];
        CHECK(frame.dwm_bytes >= 200 * MiB && frame.dwm_bytes <= 1200 * MiB);
        VramBudget sample{};
        before.set_workload_bytes(config.resident_bytes(live));
        CHECK(before.query(sample));
        CHECK(sample.shared_spill_bytes == 0 && sample.free_dedicated_vram() > 0);
        const auto incoming = trace.incoming_pages[i];
        const auto plan = guard.step(sample, live, target, config.kv_page_bytes * incoming);
        CHECK(plan.can_proceed);
        evicted |= plan.actions.evict_dyn_expert_slots != 0;
        restored |= plan.actions.restore_dyn_expert_slots != 0 || plan.actions.reload_kv_pages != 0;
        offloaded |= plan.actions.offload_kv_pages != 0;
        live = plan.actions.project(live);
        CHECK(live.dyn_slots >= config.min_dyn_slots && live.dyn_slots <= target.dyn_slots);
        CHECK(live.kv_pages >= config.min_kv_pages && live.kv_pages <= target.kv_pages);
        live.kv_pages += incoming;
        target.kv_pages += incoming;

        after.set_workload_bytes(config.resident_bytes(live));
        CHECK(after.query(sample));
        CHECK(sample.shared_spill_bytes == 0);
        CHECK(sample.free_dedicated_vram() >= config.min_headroom_bytes);
        // Cross-check the accounting separately from replay and resident_bytes.
        const auto used = frame.fixed_usage_bytes + frame.dwm_bytes +
            (64ull * live.dyn_slots + 2ull * live.kv_pages + (live.spec_draft ? 256 : 0)) * MiB;
        CHECK(used + config.min_headroom_bytes <= frame.dedicated_budget_bytes);
        CHECK(sample.dedicated_usage_bytes == used);

        unguarded.set_workload_bytes(config.resident_bytes(target));
        CHECK(unguarded.query(sample));
        baseline_spilled |= sample.shared_spill_bytes != 0;
    }
    CHECK(baseline_spilled && evicted && restored && offloaded);
}

} // namespace test

int main() {
    for (std::uint32_t seed = 1; seed <= workload::traces; ++seed) {
        ::test::run_trace(seed, false);
    }
    for (std::uint32_t seed = 1; seed <= 1024; ++seed) {
        ::test::run_trace(workload::traces + seed, true);
    }
}
