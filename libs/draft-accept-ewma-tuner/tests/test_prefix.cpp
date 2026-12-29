#include "check.hpp"

int main() {
    // Exhaust all legal pairs, including no draft, a rejection at each position,
    // and full acceptance with no observed rejection.
    for (std::size_t width = 1; width <= draft_accept::max_width; ++width) {
        for (std::size_t accepted = 0; accepted < width; ++accepted) {
            draft_accept::TunerConfig config;
            config.initial_width = width;
            draft_accept::AdaptiveWidthTuner tuner(config);
            const draft_accept::RoundTiming timing{
                width, 0.4 * static_cast<double>(width - 1), 2.0};
            CHECK(tuner.observe_prefix(timing, accepted));
            const auto& tracker = tuner.tracker();
            for (std::size_t i = 0; i < draft_accept::max_positions; ++i) {
                double sample = 0.5;
                if (i < accepted) {
                    sample = 1.0;
                } else if (i == accepted && i < width - 1) {
                    sample = 0.0;
                }
                const auto state = tracker.alpha()[i];
                CHECK(test::near(state.fast, sample + (0.5 - sample) *
                                 std::exp(-1.0 / config.tracker.tau_fast)));
                CHECK(test::near(state.slow, sample + (0.5 - sample) *
                                 std::exp(-1.0 / config.tracker.tau_slow)));
            }
            CHECK(tracker.verify_ms()[width - 1].fast > 1.0);
            if (width == 1) {
                CHECK(tracker.draft_ms_per_token().fast == config.tracker.draft_ms_per_token);
                CHECK(tracker.draft_ms_per_token().slow == config.tracker.draft_ms_per_token);
            } else {
                CHECK(tracker.draft_ms_per_token().fast > config.tracker.draft_ms_per_token);
            }
        }
    }

    // Once bypassed, no new positions are seen until an external probe runs.
    auto config = test::tiered_config();
    config.tracker.initial_alpha = 0.0;
    config.initial_width = 8;
    draft_accept::AdaptiveWidthTuner tuner(config);
    for (int i = 0; i < 100; ++i) {
        CHECK(tuner.observe_prefix(test::timing(config.tracker, tuner.width()), 0));
    }
    CHECK(tuner.width() == 1);
    for (int i = 0; i < 14; ++i) {
        CHECK(tuner.observe_prefix(test::timing(config.tracker, 16), 15));
    }
    CHECK(tuner.width() == 16);
}
