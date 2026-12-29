#include "check.hpp"
#include "wddm/guard.hpp"

int main() {
    using namespace wddm;
    constexpr GuardConfig config{.min_dyn_slots = 2, .min_kv_pages = 8};
    constexpr Residency resident{5, 24, true};
    WddmPressureGuard guard(config);
    CHECK(guard.state() == PressureState::Green);

    // A single byte below the reserve needs an entire expert slot.
    auto d = guard.step({4096 * MiB, 3296 * MiB + 1}, resident);
    CHECK(d.state == PressureState::YellowTrim && d.can_proceed);
    CHECK(d.actions == Actions{1, 0, false});
    CHECK(d.actions.project(resident) == Residency{4, 24, true});

    // 195 MiB requires all three disposable slots and two 2 MiB pages.
    d = guard.step({4096 * MiB, 3491 * MiB}, resident);
    CHECK(d.actions == Actions{3, 2, false});
    CHECK(d.can_proceed && d.state == PressureState::YellowTrim);
    d = guard.step({4096 * MiB, 3520 * MiB}, resident);
    CHECK(d.actions == Actions{3, 16, false});
    d = guard.step({4096 * MiB, 3520 * MiB + 1}, resident);
    CHECK(d.actions == Actions{3, 16, true});
    CHECK(d.can_proceed && d.state == PressureState::RedEmergency);
    CHECK(d.actions.project(resident) == Residency{2, 8, false});

    d = guard.step({4096 * MiB, 3776 * MiB + 1}, resident);
    CHECK(!d.can_proceed && d.state == PressureState::RedEmergency);
    CHECK(d.actions == Actions{3, 16, true});
    d = guard.step({4096 * MiB, 4096 * MiB}, {1, 0, false});
    CHECK(!d.can_proceed && d.actions == Actions{});

    // Reported spill takes precedence even when local free space looks healthy.
    d = guard.step({4096 * MiB, 1024 * MiB, 65 * MiB}, resident, {10, 80, true});
    CHECK(d.state == PressureState::RedEmergency && d.can_proceed);
    CHECK(d.actions == Actions{2, 0, false});
    // Over-budget usage and the explicit spill refer to the same bytes.
    d = guard.step({4096 * MiB, 4128 * MiB, 32 * MiB}, {15, 8, false});
    CHECK(d.state == PressureState::RedEmergency && d.can_proceed);
    CHECK(d.actions == Actions{13, 0, false});
    d = guard.step({4096 * MiB, 4096 * MiB, 32 * MiB + 1}, {15, 8, false});
    CHECK(!d.can_proceed);

    // A request larger than the available free space must also pay its overrun.
    d = guard.step({4096 * MiB, 4080 * MiB}, {20, 8, false}, {}, 112 * MiB);
    CHECK(d.actions == Actions{14, 0, false});
    CHECK(d.can_proceed);
}
