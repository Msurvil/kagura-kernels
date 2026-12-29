#include "check.hpp"
#include "wddm/guard.hpp"

int main() {
    using namespace wddm;
    constexpr GuardConfig config{};
    constexpr ReplayFrame trough{4096 * MiB, 2048 * MiB, 200 * MiB};
    constexpr ReplayFrame peak{4096 * MiB, 2048 * MiB, 1200 * MiB};
    constexpr ReplayFrame frames[]{trough, peak, peak, peak};
    ReplayBudgetSource source(frames);
    WddmPressureGuard guard(config);
    Residency live{16, 12, false};
    VramBudget sample{};
    source.set_workload_bytes(config.resident_bytes(live));
    CHECK(source.query(sample));
    CHECK(sample.free_dedicated_vram() == 800 * MiB);
    CHECK(guard.step(sample, live).actions == Actions{});

    // An unannounced 1000 MiB jump can outrun the default 800 MiB buffer.
    CHECK(source.query(sample));
    CHECK(sample.shared_spill_bytes == 200 * MiB);
    auto d = guard.step(sample, live);
    CHECK(d.state == PressureState::RedEmergency && !d.can_proceed);
    CHECK(d.actions == Actions{15, 11, false});

    // Only part of the requested release completed. The next decision must
    // use actual residency instead of assuming that the first plan succeeded.
    live.dyn_slots -= 8;
    source.set_workload_bytes(config.resident_bytes(live));
    CHECK(source.query(sample));
    CHECK(sample.free_dedicated_vram() == 312 * MiB);
    d = guard.step(sample, live);
    CHECK(d.actions == Actions{7, 11, false} && !d.can_proceed);
    live = d.actions.project(live);
    source.set_workload_bytes(config.resident_bytes(live));
    CHECK(source.query(sample));
    CHECK(sample.free_dedicated_vram() == 782 * MiB);
    d = guard.step(sample, live);
    CHECK(d.actions == Actions{} && !d.can_proceed);

    // A new request can require trimming even at a safe pre-allocation sample.
    source.rewind();
    CHECK(source.query(sample));
    d = guard.step(sample, live, {}, 983 * MiB);
    CHECK(!d.can_proceed);
    d = guard.step(sample, live, {}, 982 * MiB);
    CHECK(d.can_proceed && d.actions == Actions{});
}
