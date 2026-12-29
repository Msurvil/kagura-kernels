#include "test_support.hpp"

#include <array>

int main() {
    using pin_mon::GiB;
    using enum pin_mon::Tier;
    struct Step {
        std::uint64_t free;
        pin_mon::Tier expected;
    };
    constexpr Step steps[] = {
        {48 * GiB, PinnedLocked},
        {20 * GiB + 1, PinnedLocked},
        {20 * GiB, PageableTier25},
        {24 * GiB - 1, PageableTier25},
        {20 * GiB + 1, PageableTier25},
        {24 * GiB, PinnedLocked},
        {12 * GiB + 1, PageableTier25},
        {12 * GiB, ColdStorage},
        {16 * GiB - 1, ColdStorage},
        {12 * GiB + 1, ColdStorage},
        {16 * GiB, PageableTier25},
        {23 * GiB, PageableTier25},
        {24 * GiB, PinnedLocked},
        {0, ColdStorage},
        {48 * GiB, PinnedLocked},
    };
    for (const bool physical : {true, false}) {
        pin_mon::PinBudgetController controller;
        for (const auto& step : steps) {
            const auto reading = physical ? test::ram(step.free) : test::ram(80 * GiB, step.free);
            const auto state = controller.update(reading);
            test::check(state.tier == step.expected);
            test::check(state.fallback_tier() ==
                        (step.expected == ColdStorage ? ColdStorage : PageableTier25));
            const bool admitted = controller.try_reserve_pin(1);
            test::check(admitted == (step.expected == PinnedLocked));
            if (admitted) {
                test::check(controller.release_pin(1));
            }
        }
    }

    constexpr std::array trace{
        test::ram(76 * GiB), test::ram(19 * GiB), test::ram(18 * GiB),
        test::ram(9 * GiB), test::ram(28 * GiB),
    };
    pin_mon::MockRamSampler sampler(trace);
    pin_mon::PinBudgetController controller;
    test::check(controller.poll(sampler).tier == PinnedLocked);
    test::check(controller.try_reserve_pin(6 * GiB));
    auto state = controller.poll(sampler);
    test::check(state.tier == PageableTier25 && state.max_pin_bytes == 7 * GiB);
    test::check(state.bytes_to_downgrade() == 6 * GiB);
    test::check(controller.release_pin(2 * GiB));
    state = controller.poll(sampler);
    test::check(state.downgraded_bytes == 2 * GiB && state.bytes_to_downgrade() == 4 * GiB);
    state = controller.poll(sampler);
    test::check(state.tier == ColdStorage && state.current_pinned == 4 * GiB);
    test::check(controller.release_pin(state.bytes_to_downgrade()));
    state = controller.poll(sampler);
    test::check(state.tier == PinnedLocked && state.downgraded_bytes == 6 * GiB);
    test::check(controller.try_reserve_pin(GiB));
    state = controller.poll(sampler);
    test::check(state.tier == ColdStorage && !state.telemetry && state.max_pin_bytes == 0);
    test::check(!controller.try_reserve_pin(1) && controller.release_pin(GiB));
    test::check(controller.snapshot().downgraded_bytes == 7 * GiB);
}
