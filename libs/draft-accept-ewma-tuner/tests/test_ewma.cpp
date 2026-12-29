#include "check.hpp"

#include <array>

int main() {
    draft_accept::TrackerConfig config;
    config.initial_alpha = 0.25;
    config.tau_fast = 2.0;
    config.tau_slow = 20.0;
    draft_accept::EwmaTracker tracker(config);
    const std::array rates{0.85, 0.4, 0.0};

    for (int n = 1; n <= 200; ++n) {
        CHECK(tracker.observe({4, 1.5, 2.0}, rates));
        const double fast = std::exp(-n / config.tau_fast);
        const double slow = std::exp(-n / config.tau_slow);
        for (std::size_t i = 0; i < rates.size(); ++i) {
            const auto alpha = tracker.alpha()[i];
            CHECK(test::near(alpha.fast, rates[i] + (0.25 - rates[i]) * fast));
            CHECK(test::near(alpha.slow, rates[i] + (0.25 - rates[i]) * slow));
        }
        CHECK(tracker.alpha()[3].fast == 0.25);
        CHECK(tracker.alpha()[3].slow == 0.25);
        CHECK(test::near(tracker.draft_ms_per_token().fast, 0.5 - 0.3 * fast));
        CHECK(test::near(tracker.draft_ms_per_token().slow, 0.5 - 0.3 * slow));
        CHECK(test::near(tracker.verify_ms()[3].fast, 2.0 - fast));
        CHECK(test::near(tracker.verify_ms()[3].slow, 2.0 - slow));
        CHECK(tracker.verify_ms()[0].fast == 1.0);
        CHECK(tracker.verify_ms()[15].slow == 1.0);
        const auto predictions = tracker.predict();
        CHECK(test::near(predictions[3].round_ms, 3.5 - 0.95 * (fast + slow)));
        const double gap = 0.6 * (fast - slow);
        const double weight = 0.5 / (1.0 + 1600.0 * gap * gap);
        const double effective = 0.85 - 0.6 * ((1.0 - weight) * fast + weight * slow);
        CHECK(test::near(predictions[1].expected_accepted, effective));
    }

    // Switching measured width only ages the timing series that was observed.
    const auto previous = tracker.verify_ms()[3];
    const auto first = tracker.alpha()[0];
    CHECK(tracker.observe({2, 0.01, 0.75}, {}));
    CHECK(tracker.verify_ms()[3].fast == previous.fast);
    CHECK(tracker.verify_ms()[3].slow == previous.slow);
    CHECK(tracker.alpha()[0].fast == first.fast);
    CHECK(tracker.alpha()[0].slow == first.slow);
    CHECK(tracker.verify_ms()[1].fast < tracker.verify_ms()[1].slow);
    CHECK(tracker.draft_ms_per_token().fast < tracker.draft_ms_per_token().slow);
}
