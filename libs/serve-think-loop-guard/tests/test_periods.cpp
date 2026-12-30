#include "check.hpp"
#include "think_loop/loop_guard.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>

int main() {
    using namespace think_loop;
    for (const std::uint16_t repetitions : std::array<std::uint16_t, 3>{2, 3, 7}) {
        LoopGuard guard({256, repetitions});
        for (unsigned period = 1; period <= LoopGuard::period_limit; ++period) {
            guard.reset();
            const auto threshold = period * repetitions;
            for (unsigned i = 0; i < threshold + period; ++i) {
                const auto event = guard.observe_token(i % period);
                if (i + 1 < threshold) {
                    CHECK(!event);
                } else {
                    CHECK(event.reason == LoopReason::PeriodicSuffix);
                    CHECK(event.period == period);
                }
            }
            CHECK(!guard.observe_token(0xffffffffU));
        }
    }

    // A recurring final pair can mask older candidates with the same key.
    LoopGuard pairs;
    constexpr std::array<TokenId, 8> phrase{1, 2, 3, 4, 5, 6, 3, 4};
    for (unsigned i = 0; i < phrase.size() * 2; ++i) {
        const auto event = pairs.observe_token(phrase[i % phrase.size()]);
        if (i + 1 == phrase.size() * 2) {
            CHECK(event.period == phrase.size());
        } else {
            CHECK(!event);
        }
    }

    LoopGuard limited({63, 2});
    for (unsigned i = 0; i < 640; ++i) {
        CHECK(!limited.observe_token(i % 64));
    }
    LoopGuard one({1, 4});
    for (unsigned i = 0; i < 10; ++i) {
        CHECK(static_cast<bool>(one.observe_token(0xffffffffU)) == (i >= 3));
    }
    one.reset();
    CHECK(!one.observe_token(0xffffffffU));

    for (const LoopGuardConfig invalid : {LoopGuardConfig{0}, LoopGuardConfig{257},
         LoopGuardConfig{1, 1}, LoopGuardConfig{1, 0}, LoopGuardConfig{1, 2, 1},
         LoopGuardConfig{1, 2, 0, LoopAction::None}}) {
        bool rejected = false;
        try {
            LoopGuard bad(invalid);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
    }
    return 0;
}
