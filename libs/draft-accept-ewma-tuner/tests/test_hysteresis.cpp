#include "check.hpp"

int main() {
    draft_accept::TunerConfig config;
    config.tracker.tau_fast = 0.0001;
    config.tracker.tau_slow = 0.0002;
    config.tracker.draft_ms_per_token = 0.0;
    config.dwell_rounds = 3;
    config.delta_pct = 25.0;
    draft_accept::AdaptiveWidthTuner tuner(config);
    const draft_accept::RoundTiming timing{1, 0.0, 1.0};
    const auto sample = [&](double first, double second) {
        draft_accept::AcceptanceProfile rates{};
        rates[0] = first;
        rates[1] = second;
        CHECK(tuner.observe(timing, rates));
    };

    sample(0.25, 0.0);
    sample(0.25, 0.0);
    CHECK(tuner.width() == 1 && tuner.candidate() == 2 && tuner.streak() == 2);
    sample(0.249, 0.0);
    CHECK(tuner.width() == 1 && tuner.candidate() == 1 && tuner.streak() == 0);

    sample(0.25, 0.0);
    sample(0.25, 1.0);
    CHECK(tuner.candidate() == 3 && tuner.streak() == 1);
    sample(0.25, 1.0);
    sample(0.25, 0.0);
    CHECK(tuner.candidate() == 2 && tuner.streak() == 1);
    sample(0.25, 0.0);
    CHECK(tuner.width() == 1);
    sample(0.25, 0.0);
    CHECK(tuner.width() == 2 && tuner.streak() == 0);

    // Equal scores retain the incumbent even with a zero threshold.
    config.initial_width = 8;
    config.delta_pct = 0.0;
    draft_accept::AdaptiveWidthTuner tied(config);
    for (int i = 0; i < 10; ++i) {
        CHECK(tied.observe(timing, test::profile(0.0)));
        CHECK(tied.width() == 8 && tied.streak() == 0);
    }

    // Collapse has to persist too. A short recovery cancels pending bypass.
    config.tracker.draft_ms_per_token = 0.2;
    config.initial_width = 3;
    draft_accept::AdaptiveWidthTuner collapse(config);
    for (int i = 0; i < 6; ++i) {
        const auto rates = test::profile(i == 2 ? 0.55 : 0.15);
        CHECK(collapse.observe(test::timing(config.tracker, collapse.width()), rates));
        CHECK(collapse.width() == (i == 5 ? 1u : 3u));
    }
}
