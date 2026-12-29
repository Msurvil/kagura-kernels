#include "check.hpp"
#include "ddr5/tuner.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

using namespace ddr5;

int main() {
    PrefetchSweepConfig c;
    CHECK(c.distances.size() == 10);
    CHECK(c.hints.size() == 5);
    CHECK(c.patterns.size() == 3);
    CHECK(c.working_sets.size() == 4);
    const auto set = c.working_sets.back();
    std::vector<Prefetch> log;
    const PrefetchAutotuner tuner(c);
    const auto run = [&] {
        return tuner.tune(Pattern::columns, set, [&](Prefetch choice) {
            log.push_back(choice);
            return choice == Prefetch{Hint::T2, 24} ? 1. : 2.;
        });
    };
    const auto result = run();
    CHECK(result.measurements.size() == 50);
    CHECK(log.size() == 37 * c.samples);
    CHECK(log.front() == result.prediction.initial);
    CHECK(log[0] != log[37]);
    CHECK((result.best.choice == Prefetch{Hint::T2, 24}));
    CHECK(result.best.gb_per_second() == 64);
    CHECK(result.predicted_ns_per_line == 2.);
    for (auto m : result.measurements)
        CHECK(m.ns_per_line == (m.choice == result.best.choice ? 1. : 2.));
    const auto original = log;
    log.clear();
    run();
    CHECK(log == original);

    // Sixteen lines fill one row, so no column has a next line to prefetch.
    log.clear();
    const auto single = tuner.tune(Pattern::columns, {Tier::L1, c.row_bytes}, [&](Prefetch p) {
        log.push_back(p);
        return 1.;
    });
    CHECK(single.measurements.size() == 50);
    CHECK(single.best.choice == Prefetch{});
    CHECK(log == std::vector<Prefetch>(c.samples));
    // The first column of a partial third row can look two visits ahead.
    log.clear();
    tuner.tune(Pattern::columns, {Tier::L1, 2 * c.row_bytes + line_bytes}, [&](Prefetch p) {
        log.push_back(p);
        CHECK(p.distance_lines == 0 || p.distance_lines == 2);
        return 1.;
    });
    CHECK(log.size() == 5 * c.samples);

    auto equal = [](Prefetch) { return 1.; };
    std::reverse(c.hints.begin(), c.hints.end());
    std::reverse(c.distances.begin(), c.distances.end());
    CHECK(PrefetchAutotuner(c).tune(Pattern::stream, set, equal).best.choice == Prefetch{});
    c.hints = {Hint::T2, Hint::T1, Hint::T1};
    c.distances = {12, 4};
    const auto tied = PrefetchAutotuner(c).tune(Pattern::stream, set, equal);
    CHECK((tied.best.choice == Prefetch{Hint::T1, 4}));
    CHECK(!tied.predicted_ns_per_line.has_value());

    c.hints = {Hint::T0};
    c.distances = {4};
    const double times[]{2., 1000., 1., 4.};
    for (auto count : {3u, 4u}) {
        c.samples = count;
        std::size_t i = 0;
        auto one = PrefetchAutotuner(c).tune(Pattern::stream, set, [&](Prefetch) { return times[i++]; });
        CHECK(one.best.ns_per_line == (count == 3 ? 2. : 3.));
    }

    for (double bad : {-1., 0., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        expect_throw<std::domain_error>([&] {
            tuner.tune(Pattern::stream, set, [bad](Prefetch) { return bad; });
        });
    }
    auto reject = [](auto change) {
        PrefetchSweepConfig invalid;
        change(invalid);
        expect_throw<std::invalid_argument>([&] { PrefetchAutotuner t(invalid); });
    };
    reject([](auto& v) { v.samples = 0; });
    reject([](auto& v) { v.min_sample_bytes = 0; });
    reject([](auto& v) { v.row_bytes = 0; });
    reject([](auto& v) { v.row_bytes = 65; });
    reject([](auto& v) { v.hints.clear(); });
    reject([](auto& v) { v.distances.clear(); });
    reject([](auto& v) { v.patterns.clear(); });
    reject([](auto& v) { v.working_sets.clear(); });
    reject([](auto& v) { v.working_sets.front().bytes = 0; });
    reject([](auto& v) { v.working_sets.front().bytes = 129; });
}
