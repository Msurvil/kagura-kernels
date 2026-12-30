#include "check.hpp"
#include "trs/schedule.hpp"

#include <limits>

int main() {
    using Limits = std::numeric_limits<double>;
    constexpr auto last = std::numeric_limits<std::uint64_t>::max();
    for (const auto kind : {trs::Schedule::Cosine, trs::Schedule::WSD, trs::Schedule::Linear,
                            trs::Schedule::ConstantWithWarmup, trs::Schedule::InverseSqrt}) {
        for (auto tail : {trs::Tail::Cosine, trs::Tail::Exponential, trs::Tail::Sqrt}) {
            for (auto fraction : {0.0, 0.5, 0.875, 1.0}) {
                for (auto warmup : {0u, 1u, 11u, 99u}) {
                    trs::ScheduleConfig c{kind, warmup, 100, 0.003, 1e-7, fraction, tail};
                    CHECK(trs::lr_at(c, 0) == (warmup ? 0 : c.lr_max));
                    CHECK(trs::lr_at(c, warmup) == c.lr_max);
                    CHECK(trs::lr_at(c, 100) == c.lr_min);
                    CHECK(trs::lr_at(c, last) == c.lr_min);
                    double prior = 0;
                    for (unsigned i = 0; i <= 100; ++i) {
                        const double lr = trs::lr_at(c, i);
                        CHECK(std::isfinite(lr) && lr >= 0 && lr <= c.lr_max);
                        CHECK(i <= warmup ? lr >= prior : lr <= prior);
                        if (i >= warmup) {
                            CHECK(lr >= c.lr_min);
                        }
                        prior = lr;
                    }
                    if (kind == trs::Schedule::WSD) {
                        const auto plateau = warmup + std::min(99u - warmup,
                            static_cast<unsigned>(fraction * (100 - warmup)));
                        CHECK(trs::lr_at(c, plateau) == c.lr_max);
                        CHECK(trs::lr_at(c, plateau + 1) < c.lr_max);
                    }
                    c.total_steps = last;
                    c.warmup_steps = last - 2;
                    CHECK(test::near(trs::lr_at(c, last - 2), c.lr_max));
                    CHECK(std::isfinite(trs::lr_at(c, last - 1)));
                    if (kind == trs::Schedule::InverseSqrt) {
                        CHECK(test::near(trs::lr_at(c, last - 1), (c.lr_min + c.lr_max) / 2));
                    }
                    c.warmup_steps = 0;
                    CHECK(std::isfinite(trs::lr_at(c, last - 1)));
                    auto lr = trs::LearningRate::restore({c, last});
                    CHECK(lr.next() == c.lr_min && lr.state().step == last);
                }
            }
        }
    }

    trs::ScheduleConfig c{trs::Schedule::WSD, 1, 4, Limits::max(), 0, 0, trs::Tail::Exponential};
    for (double rate : {Limits::denorm_min(), 1e-15, 100.0, Limits::max()}) {
        c.exponential_rate = rate;
        CHECK(std::isfinite(trs::lr_at(c, 2)));
        CHECK(trs::lr_at(c, 2) >= 0 && trs::lr_at(c, 3) <= trs::lr_at(c, 2));
    }
    c.lr_max = 0;
    CHECK(trs::lr_at(c, 2) == 0);
    const auto reject = [](trs::ScheduleConfig bad) {
        CHECK(!trs::valid(bad));
        test::throws<std::invalid_argument>([&] { (void)trs::LearningRate(bad); });
        test::throws<std::invalid_argument>([&] { (void)trs::lr_at(bad, 1); });
    };
    reject({trs::Schedule::Linear, 1, 1});
    reject({trs::Schedule::Cosine, 0, 0});
    reject({trs::Schedule::WSD, 5, 4});
    reject({static_cast<trs::Schedule>(99)});
    reject({trs::Schedule::Cosine, 1, 2, 1, 2});
    reject({trs::Schedule::Cosine, 0, 1, 1, 0, 1.1});
    c.tail = static_cast<trs::Tail>(4);
    reject(c);
    for (auto bad : {-1.0, Limits::infinity(), Limits::quiet_NaN()}) {
        c = {};
        c.lr_max = bad;
        reject(c);
        c = {};
        c.lr_min = bad;
        reject(c);
        c = {};
        c.stable_fraction = bad;
        reject(c);
        c = {};
        c.exponential_rate = bad;
        reject(c);
    }
}
