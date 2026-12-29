#include "check.hpp"

#include <random>

int main() {
    std::mt19937 random(52473);
    draft_accept::TunerConfig config;
    config.dwell_rounds = 1;
    config.delta_pct = 0.0;
    // Set both gains to one to isolate scoring from smoothing.
    config.tracker.tau_fast = 0.0001;
    config.tracker.tau_slow = 0.0002;

    for (int trial = 0; trial < 512; ++trial) {
        draft_accept::AcceptanceProfile profile{};
        for (auto& p : profile) {
            p = static_cast<double>(random() % 101) / 100.0;
        }
        for (auto& cost : config.tracker.verify_ms) {
            cost = 0.5 + static_cast<double>(random() % 1000) / 1000.0;
        }
        config.tracker.draft_ms_per_token = static_cast<double>(random() % 250) / 1000.0;
        draft_accept::AdaptiveWidthTuner tuner(config);
        CHECK(tuner.observe(test::timing(config.tracker, 1), profile));
        const auto predictions = tuner.tracker().predict();
        long double best = 0;
        std::size_t optimal = 0;
        for (std::size_t m = 1; m <= draft_accept::max_width; ++m) {
            // Independent oracle using the distribution of the first rejection.
            long double expected = 0;
            long double remaining = 1;
            for (std::size_t k = 0; k < m - 1; ++k) {
                expected += k * remaining * (1.0L - profile[k]);
                remaining *= profile[k];
            }
            expected += (m - 1) * remaining;
            const long double ms = config.tracker.verify_ms[m - 1] +
                static_cast<long double>(m - 1) * config.tracker.draft_ms_per_token;
            const long double rate = (1.0L + expected) / ms;
            const auto predicted = predictions[m - 1];
            CHECK(test::near(predicted.expected_accepted, static_cast<double>(expected)));
            CHECK(test::near(predicted.round_ms, static_cast<double>(ms)));
            CHECK(test::near(predicted.tokens_per_ms, static_cast<double>(rate)));
            if (rate > best) {
                best = rate;
                optimal = m;
            }
        }
        CHECK(tuner.width() == optimal);
    }

    // Only timing changes. The actual cost must displace a formerly optimal width.
    config.tracker.initial_alpha = 1.0;
    config.tracker.draft_ms_per_token = 0.0;
    config.tracker.verify_ms.fill(1.0);
    draft_accept::AdaptiveWidthTuner tuner(config);
    CHECK(tuner.observe({1, 0.0, 1.0}, {}));
    CHECK(tuner.width() == 16);
    CHECK(tuner.observe({16, 0.0, 2.0}, {}));
    CHECK(tuner.width() == 15);
    CHECK(tuner.observe({15, 28.0, 1.0}, {}));
    CHECK(tuner.width() == 1);
}
