#include "check.hpp"
#include "wddm/guard.hpp"

int main() {
    using namespace wddm;
    constexpr GuardConfig config{.cooldown_epochs = 2};
    WddmPressureGuard guard(config);
    constexpr Residency current{2, 8, false};
    constexpr Residency target{6, 13, true};
    constexpr VramBudget low{4096 * MiB, 3296 * MiB + 1};
    constexpr VramBudget high{4096 * MiB, 2300 * MiB};
    constexpr VramBudget upper_edge{4096 * MiB, 2696 * MiB};

    auto d = guard.step({4096 * MiB, 3296 * MiB}, current, target);
    CHECK(d.state == PressureState::Green && d.actions == Actions{});
    CHECK(guard.step(upper_edge, current, target).actions == Actions{});
    CHECK(guard.step(low, current, target).state == PressureState::YellowTrim);
    for (int i = 0; i < 20; ++i) {
        d = guard.step(high, current, target);
        CHECK(d.state == PressureState::RegrowCooldown && d.actions == Actions{});
        d = guard.step(upper_edge, current, target);
        CHECK(d.state == PressureState::RegrowCooldown && d.actions == Actions{});
    }
    for (int i = 0; i < 2; ++i) {
        CHECK(guard.step(high, current, target).state == PressureState::RegrowCooldown);
    }
    // An emergency restarts the hold even after two quiet epochs.
    d = guard.step({4096 * MiB, 2300 * MiB, 1}, current, target);
    CHECK(d.state == PressureState::RedEmergency && d.actions == Actions{1});
    for (int i = 0; i < 2; ++i) {
        CHECK(guard.step(high, current, target).state == PressureState::RegrowCooldown);
    }
    // 396 MiB above high water: 256 for draft, 10 for KV, 128 for slots.
    d = guard.step(high, current, target);
    CHECK(d.state == PressureState::Green && d.can_proceed);
    CHECK(d.actions == Actions{0, 0, false, 2, 5, true});
    CHECK(d.actions.project(current) == Residency{4, 13, true});

    // Leave space for pending growth and skip a draft that cannot fit.
    d = guard.step(high, current, target, 322 * MiB);
    CHECK(d.actions == Actions{0, 0, false, 1, 5, false});
    d = guard.step(high, current, target, 396 * MiB - 1);
    CHECK(d.actions == Actions{});
    d = guard.step(high, target, current);
    CHECK(d.actions == Actions{});

    WddmPressureGuard immediate({.cooldown_epochs = 0});
    CHECK(immediate.step(low, current).state == PressureState::YellowTrim);
    CHECK(immediate.step(upper_edge, current, target).actions == Actions{});
    CHECK(immediate.step(high, current, target).state == PressureState::Green);
}
