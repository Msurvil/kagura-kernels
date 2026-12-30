#include "check.hpp"
#include "trs/schedule.hpp"

#include <numbers>

int main() {
    trs::ScheduleConfig c{trs::Schedule::Cosine, 4, 24, 1.25, 0.25, 0.5};
    for (const auto kind : {trs::Schedule::Cosine, trs::Schedule::WSD, trs::Schedule::Linear,
                            trs::Schedule::ConstantWithWarmup, trs::Schedule::InverseSqrt}) {
        c.kind = kind;
        for (auto tail : {trs::Tail::Exponential, trs::Tail::Sqrt, trs::Tail::Cosine}) {
            c.tail = tail;
            trs::LearningRate lr(c);
            for (std::uint64_t step = 0; step <= 26; ++step) {
                const double s = static_cast<double>(step);
                double expected = c.lr_max;
                if (step < 4) {
                    expected = c.lr_max * (s / 4);
                } else if (step >= 24) {
                    expected = c.lr_min;
                } else {
                    const double t = (s - 4) / 20;
                    switch (kind) {
                    case trs::Schedule::Linear:
                        expected = c.lr_max - t;
                        break;
                    case trs::Schedule::ConstantWithWarmup:
                        break;
                    case trs::Schedule::Cosine:
                        expected = c.lr_min + 0.5 * (1 + std::cos(std::numbers::pi * t));
                        break;
                    case trs::Schedule::InverseSqrt: {
                        const double floor = 1 / std::sqrt(24.0);
                        expected = c.lr_min + (1 / std::sqrt(s) - floor) / (0.5 - floor);
                        break;
                    }
                    case trs::Schedule::WSD:
                        if (s > 14) {
                            const double x = (s - 14) / 10;
                            if (tail == trs::Tail::Cosine) {
                                expected = c.lr_min + (1 + std::cos(std::numbers::pi * x)) / 2;
                            } else if (tail == trs::Tail::Sqrt) {
                                expected = c.lr_max - std::sqrt(x);
                            } else {
                                const double end = std::exp(-5.0);
                                expected = c.lr_min + (std::exp(-5 * x) - end) / (1 - end);
                            }
                        }
                        break;
                    }
                }
                const double stateless = trs::lr_at(c, step);
                CHECK(test::near(expected, stateless));
                CHECK(lr.state().step == step);
                CHECK(test::same(lr.current(), stateless));
                auto restored = trs::LearningRate::restore(lr.state());
                CHECK(test::same(restored.next(), stateless));
                CHECK(test::same(lr.next(), stateless));
                CHECK(lr.state() == restored.state());
            }
        }
    }
}
