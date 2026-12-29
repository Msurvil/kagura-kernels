#include "check.hpp"
#include "wddm/guard.hpp"

#include <limits>
#include <stdexcept>

namespace test {

void expect_invalid(wddm::GuardConfig config) {
    try {
        const wddm::WddmPressureGuard guard(config);
        CHECK(false);
    } catch (const std::invalid_argument&) {
    }
}

} // namespace test

int main() {
    using namespace wddm;
    ::test::expect_invalid({.min_headroom_bytes = 0});
    ::test::expect_invalid({.regrow_above_bytes = 800 * MiB});
    ::test::expect_invalid({.regrow_above_bytes = 799 * MiB});
    ::test::expect_invalid({.dyn_slot_bytes = 0});
    ::test::expect_invalid({.kv_page_bytes = 0});
    ::test::expect_invalid({.spec_draft_bytes = 0});

    constexpr auto max_bytes = (std::numeric_limits<std::uint64_t>::max)();
    constexpr auto max_count = (std::numeric_limits<std::uint32_t>::max)();
    constexpr GuardConfig config{.min_headroom_bytes = 1, .regrow_above_bytes = 2,
                                 .cooldown_epochs = max_count,
                                 .dyn_slot_bytes = 1, .kv_page_bytes = 1,
                                 .spec_draft_bytes = 1, .min_dyn_slots = 0,
                                 .min_kv_pages = 0};
    WddmPressureGuard guard(config);
    constexpr Residency full{max_count, max_count, true};
    auto d = guard.step({max_bytes, 0}, {}, full);
    CHECK(d.actions.project({}) == full);
    CHECK(config.resident_bytes(full) == 2ull * max_count + 1);
    d = guard.step({max_bytes, max_bytes}, full, {}, 2ull * max_count);
    CHECK(d.actions.project(full) == Residency{} && d.can_proceed);
    d = guard.step({max_bytes, max_bytes, max_bytes}, full);
    CHECK(!d.can_proceed && d.actions.project(full) == Residency{});
    d = guard.step({max_bytes, max_bytes}, full, {}, max_bytes);
    CHECK(!d.can_proceed && d.state == PressureState::RedEmergency);
    d = guard.step({max_bytes, 0}, {}, full);
    CHECK(d.state == PressureState::RegrowCooldown && d.actions == Actions{});
    d = guard.step({0, 0}, {1, 1, true});
    CHECK(!d.can_proceed);

    auto extreme = config;
    extreme.dyn_slot_bytes = max_bytes / 2 + 1;
    extreme.kv_page_bytes = max_bytes;
    extreme.min_headroom_bytes = max_bytes - 1;
    extreme.regrow_above_bytes = max_bytes;
    CHECK(extreme.resident_bytes({2, 0, false}) == max_bytes);
    CHECK(extreme.resident_bytes({0, 2, false}) == max_bytes);
    WddmPressureGuard huge(extreme);
    d = huge.step({max_bytes, max_bytes}, {2, 0, false});
    CHECK(d.can_proceed && d.actions == Actions{2});
    d = huge.step({max_bytes, max_bytes, 1}, {1, 1, false});
    CHECK(d.can_proceed && d.actions == Actions{1, 1});
    d = huge.step({max_bytes, max_bytes, 2}, {1, 1, true});
    CHECK(!d.can_proceed && d.actions == Actions{1, 1, true});
}
