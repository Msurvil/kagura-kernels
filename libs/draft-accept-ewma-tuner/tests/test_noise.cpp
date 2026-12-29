#include "check.hpp"

#include <random>

int main() {
    // Equal expected throughput at M=2 and M=3. The observed winner repeatedly
    // changes sides with a large enough margin to qualify, but never for H rounds.
    draft_accept::TunerConfig config;
    config.initial_width = 2;
    draft_accept::AdaptiveWidthTuner alternating(config);
    int proposals = 0;
    for (int round = 0; round < 10000; ++round) {
        const double rate = round % 2 == 0 ? 0.65 : 0.35;
        CHECK(alternating.observe({2, 0.2, 1.0}, test::profile(rate)));
        if (alternating.candidate() == 3) {
            ++proposals;
        }
        CHECK(alternating.width() == 2);
    }
    CHECK(proposals > 4000);

    // Correlated acceptance jitter plus independent timing and position noise.
    std::mt19937 rng(12975);
    const auto jitter = [&]() {
        return static_cast<double>(rng()) / static_cast<double>(rng.max()) * 2.0 - 1.0;
    };
    for (const double alpha : {0.85, 0.55, 0.15}) {
        auto tiered = test::tiered_config();
        tiered.initial_width = alpha == 0.85 ? 8 : (alpha == 0.55 ? 3 : 1);
        tiered.tracker.initial_alpha = alpha;
        draft_accept::AdaptiveWidthTuner tuner(tiered);
        for (int round = 0; round < 20000; ++round) {
            auto rates = test::profile(alpha + 0.05 * jitter());
            for (auto& rate : rates) {
                rate += 0.01 * jitter();
            }
            auto timing = test::timing(tiered.tracker, tuner.width());
            timing.draft_ms *= 1.0 + 0.02 * jitter();
            timing.verify_ms *= 1.0 + 0.02 * jitter();
            CHECK(tuner.observe(timing, rates));
            CHECK(tuner.width() == tiered.initial_width);
        }
    }
}
