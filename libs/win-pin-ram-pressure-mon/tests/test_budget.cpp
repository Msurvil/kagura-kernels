#include "test_support.hpp"

int main() {
    using pin_mon::GiB;
    pin_mon::PinBudgetController controller;
    test::check(!controller.try_reserve_pin(1));
    test::check(controller.try_reserve_pin(0) && controller.release_pin(0));

    auto state = controller.update(test::ram(96 * GiB, 90 * GiB, 4 * GiB));
    test::check(state.max_pin_bytes == 64 * GiB && state.current_pinned == 0);
    test::check(controller.try_reserve_pin(64 * GiB - 1));
    test::check(!controller.try_reserve_pin(2));
    test::check(controller.try_reserve_pin(1));
    test::check(!controller.try_reserve_pin(1));
    test::check(!controller.release_pin(64 * GiB + 1));
    state = controller.snapshot();
    test::check(state.current_pinned == 64 * GiB && state.peak_pinned == 64 * GiB);
    test::check(state.rejected_attempts == 3);

    // A lower cap cannot erase pins that the caller still owns.
    state = controller.update(test::ram(40 * GiB));
    test::check(state.max_pin_bytes == 28 * GiB && state.current_pinned == 64 * GiB);
    test::check(state.bytes_to_downgrade() == 36 * GiB);
    test::check(!controller.try_reserve_pin(1));
    test::check(controller.release_pin(16 * GiB));
    state = controller.update(test::ram(40 * GiB));
    test::check(state.downgraded_bytes == 16 * GiB && state.bytes_to_downgrade() == 20 * GiB);
    test::check(controller.release_pin(22 * GiB));
    test::check(controller.try_reserve_pin(2 * GiB));
    test::check(!controller.try_reserve_pin(1));
    test::check(controller.release_pin(28 * GiB));
    state = controller.snapshot();
    test::check(state.current_pinned == 0 && state.peak_pinned == 64 * GiB);
    test::check(state.bytes_to_downgrade() == 0 && state.downgraded_bytes == 36 * GiB);
    test::check(state.rejected_attempts == 5);

    pin_mon::PinBudgetConfig config;
    config.safety_reserve = 32 * GiB;
    config.pin_cap_bytes = GiB;
    pin_mon::PinBudgetController custom(config);
    test::check(custom.update(test::ram(32 * GiB - 1)).max_pin_bytes == 0);
    test::check(custom.update(test::ram(32 * GiB)).max_pin_bytes == 0);
    test::check(!custom.try_reserve_pin(1));
    test::check(custom.update(test::ram(32 * GiB + 1)).max_pin_bytes == 1);
    test::check(custom.try_reserve_pin(1));
    test::check(custom.update(test::ram(48 * GiB)).max_pin_bytes == GiB);
    test::check(custom.try_reserve_pin(GiB - 1));
    test::check(!custom.try_reserve_pin(1));
    test::check(custom.release_pin(GiB));
}
