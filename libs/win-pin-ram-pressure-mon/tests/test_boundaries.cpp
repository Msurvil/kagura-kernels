#include "test_support.hpp"

#include <limits>
#include <stdexcept>

namespace test {

void invalid_config(pin_mon::PinBudgetConfig config) {
    try {
        const pin_mon::PinBudgetController controller(config);
        test::check(false);
    } catch (const std::invalid_argument&) {
    }
}

} // namespace test

int main() {
    using pin_mon::GiB;
    using enum pin_mon::Tier;
    test::invalid_config({0, 0, 3, 4, 2, 2});
    test::invalid_config({0, 0, 3, 4, 1, 3});
    test::invalid_config({0, 0, 3, 2, 0, 1});

    pin_mon::PinBudgetController closed({0, 0});
    test::check(closed.update(test::ram(96 * GiB)).max_pin_bytes == 0);
    test::check(!closed.try_reserve_pin(1));
    test::check(!closed.update(pin_mon::HostRamSample{}).telemetry);
    test::check(!closed.update(test::ram(97 * GiB)).telemetry);
    auto overcommit = test::ram(96 * GiB);
    overcommit.commit_used = overcommit.commit_limit + 1;
    const auto state = closed.update(overcommit);
    test::check(state.telemetry == overcommit && state.tier == ColdStorage);
    test::check(closed.update(test::ram(0)).max_pin_bytes == 0);

    constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max();
    constexpr pin_mon::HostRamSample full{max_bytes, max_bytes, max_bytes, 0, 0};
    pin_mon::PinBudgetController controller({max_bytes, 0});
    test::check(controller.update(full).max_pin_bytes == max_bytes);
    test::check(controller.try_reserve_pin(1));
    test::check(!controller.try_reserve_pin(max_bytes));
    test::check(!controller.release_pin(max_bytes));
    test::check(controller.try_reserve_pin(max_bytes - 1));
    test::check(!controller.try_reserve_pin(1));
    test::check(controller.snapshot().current_pinned == max_bytes);
    test::check(controller.update(std::nullopt).bytes_to_downgrade() == max_bytes);
    test::check(controller.release_pin(max_bytes));
    test::check(controller.update(full).tier == PinnedLocked);
    test::check(controller.try_reserve_pin(max_bytes));
    test::check(controller.update(test::ram(1)).tier == ColdStorage);
    test::check(controller.release_pin(max_bytes));
    const auto final_state = controller.snapshot();
    test::check(final_state.current_pinned == 0 && final_state.peak_pinned == max_bytes);
    test::check(final_state.downgraded_bytes == max_bytes && final_state.rejected_attempts == 2);
}
