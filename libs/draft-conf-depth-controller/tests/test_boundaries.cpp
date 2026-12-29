#include "check.hpp"
#include "conf_depth/controller.hpp"

#include <array>
#include <climits>
#include <limits>

int main() {
    using conf_depth::Config;
    using conf_depth::Controller;
    using conf_depth::StopReason;
    constexpr std::array limits{INT_MIN, -2, 0, 1, 2, 4, 7, 8, 9, INT_MAX};
    for (const int lo : limits) {
        for (const int hi : limits) {
            Config config;
            config.k_min = lo;
            config.k_max = hi;
            config.tau_stop = 1.0;
            Controller controller(config);
            const int cap = std::clamp(hi, 1, 8);
            const int floor = std::clamp(lo, 1, cap);
            CHECK(controller.config().k_min == floor);
            CHECK(controller.config().k_max == cap);
            for (const double confidence : {0.01, 1.0}) {
                controller.reset();
                const int end = confidence == 1.0 ? cap : floor;
                for (int t = 1; t <= end; ++t) {
                    const auto step = controller.step(std::array{confidence});
                    CHECK(step && step->depth == t);
                    CHECK(step->stop() == (t == end));
                    CHECK(step->next_utility.has_value() == (t < cap));
                    if (step->stop()) {
                        CHECK(step->reason == (t == cap ? StopReason::max_depth
                                                        : StopReason::low_survival));
                    }
                }
                CHECK(!controller.step(std::array{confidence}));
            }
        }
    }

    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const auto inf = std::numeric_limits<double>::infinity();
    Controller controller;
    CHECK(!controller.step(std::span<const float>{}));
    CHECK(!controller.step(std::array{1.0}, nan));
    CHECK(!controller.step(std::array{1.0}, -0.1));
    CHECK(!controller.step(std::array{1.0}, 1.1));
    const auto first = controller.step(std::array{0.75});
    CHECK(first && first->depth == 1);
    CHECK(!controller.step(std::array{0.5, 0.6}));
    const auto second = controller.step(std::array{0.5});
    CHECK(second && second->depth == 2 && second->survival == 0.375);

    for (const double value : {-0.01, 1.01, inf, nan}) {
        Config config;
        config.tau_stop = value;
        CHECK(test::invalid_argument([&] { Controller bad(config); }));
        config = Config{};
        config.decay = value;
        CHECK(test::invalid_argument([&] { Controller bad(config); }));
    }
    for (const double value : {-0.01, inf, nan, std::numeric_limits<double>::max()}) {
        Config config;
        config.draft_ms = value;
        CHECK(test::invalid_argument([&] { Controller bad(config); }));
    }
    for (const double value : {-0.01, inf, nan}) {
        Config config;
        config.verify_ms.back() = value;
        CHECK(test::invalid_argument([&] { Controller bad(config); }));
    }
    Config free;
    free.draft_ms = 0;
    free.verify_ms.fill(0.0);
    CHECK(test::invalid_argument([&] { Controller bad(free); }));
    free.verify_ms.fill(std::numeric_limits<double>::denorm_min());
    CHECK(test::invalid_argument([&] { Controller bad(free); }));
}
