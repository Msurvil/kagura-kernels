#include "check.hpp"
#include "trs/grad_clip.hpp"

#include <array>
#include <limits>

int main() {
    trs::GradClipTracker tracker({2.5, 0.0, 0.5, 2, 3, true});
    CHECK(tracker.clip_rate() == 0);
    std::array<float, 2> gradient{3, -4};
    const auto result = tracker.clip(gradient);
    CHECK(result.norm == 5 && result.coefficient == 0.5);
    CHECK(!result.skip && !result.spike);
    CHECK(gradient[0] == 1.5f && gradient[1] == -2.0f);
    CHECK(tracker.state().ema_norm == 5 && tracker.clip_rate() == 1);
    CHECK(!tracker.observe(10).spike); // Equality is not a spike.
    CHECK(tracker.state().ema_norm == 7.5);
    gradient = {0, 16};
    const auto spike = tracker.clip(gradient);
    CHECK(spike.skip && spike.spike && spike.norm == 16);
    CHECK(gradient[1] == 16 && tracker.state().ema_norm == 7.5);
    CHECK(tracker.state().accepted == 2 && tracker.state().spikes == 1);
    CHECK(tracker.observe(2.5).coefficient == 1);
    CHECK(tracker.clip_rate() == 2.0 / 3);
    CHECK(tracker.observe(0).coefficient == 1);
    CHECK(tracker.clip_rate() == 1.0 / 3);

    gradient[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(tracker.clip(gradient).skip && gradient[1] == 16);
    gradient[0] = std::numeric_limits<float>::infinity();
    CHECK(tracker.clip(gradient).skip && gradient[1] == 16);
    CHECK(tracker.observe(-1).skip);
    CHECK(tracker.state().skipped == 4);
    CHECK(tracker.clip_rate() == 1.0 / 3);
    CHECK(trs::valid(tracker.state()));

    trs::GradClipTracker cold({1, 0, 0.9, 3, 10, true});
    CHECK(!cold.observe(0).skip);
    CHECK(!cold.observe(0.5).spike && cold.state().ema_norm == 0.5);
    CHECK(cold.observe(2).skip && cold.state().ema_norm == 0.5);

    trs::GradClipTracker zero({0, 0});
    CHECK(zero.clip({}).coefficient == 1);
    gradient = {1, 0};
    CHECK(zero.clip(gradient).coefficient == 0 && gradient[0] == 0);
    trs::GradClipTracker no_skip({1, 1e-5, 0.0, 2});
    CHECK(no_skip.observe(1).coefficient == 1.0 / (1 + 1e-5));
    auto flagged = no_skip.observe(3);
    CHECK(flagged.spike && !flagged.skip);
    CHECK(no_skip.state().ema_norm == 3 && no_skip.state().clipped == 2);

    for (auto window : {1u, 3u, 63u, 64u, 65u, 191u, 256u}) {
        trs::GradClipTracker rolling({1, 0, 0.75, 4, window});
        for (unsigned i = 0; i < 900; ++i) {
            const auto sample = [](unsigned j) { return (j * 17 % 31) < 9; };
            rolling.observe(sample(i) ? 3 : 0.5);
            const auto n = std::min(i + 1, window);
            unsigned clips = 0;
            for (unsigned j = i + 1 - n; j <= i; ++j) {
                clips += sample(j);
            }
            CHECK(rolling.clip_rate() == static_cast<double>(clips) / n);
            CHECK(trs::valid(rolling.state()));
            if (i % 47 == 0) {
                rolling = trs::GradClipTracker::restore(rolling.state());
            }
        }
    }
    const auto reject = [](trs::ClipConfig bad) {
        CHECK(!trs::valid(bad));
        test::throws<std::invalid_argument>([&] { (void)trs::GradClipTracker(bad); });
    };
    reject({-1});
    reject({std::numeric_limits<double>::quiet_NaN()});
    reject({1, -1});
    reject({1, 0, 1});
    reject({1, 0, 0, 0});
    reject({1, 0, 0.5, 2, 0});
    reject({1, 0, 0.5, 2, 257});
    auto corrupt = tracker.state();
    corrupt.history[3] = 1;
    test::throws<std::invalid_argument>([&] { (void)trs::GradClipTracker::restore(corrupt); });
}
