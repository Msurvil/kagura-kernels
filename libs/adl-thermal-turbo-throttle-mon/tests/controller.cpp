// SPDX-License-Identifier: MIT
#include "check.hpp"

#include <adl/thermal.hpp>

#include <limits>
#include <numeric>
#include <string_view>
#include <type_traits>
#include <utility>

using namespace adl::thermal;

void simulator();
void convergence();
void thermal_shift();
void bandwidth_plateau();
void long_run();

namespace {

constexpr auto nan_value = std::numeric_limits<double>::quiet_NaN();
constexpr auto inf = std::numeric_limits<double>::infinity();
constexpr std::uint32_t pair_counts[] = {12, 16};

static_assert(std::is_trivially_copyable_v<Controller>);
static_assert(noexcept(std::declval<Controller&>().observe({})));

void metrics() {
    Monitor m(0.5);
    CHECK(m.metrics().frequency_drift() == 0.0);
    CHECK(m.observe({14, 1'500'000, 100'000}));
    CHECK(m.metrics().gb_s == 15 && m.metrics().ewma_gb_s == 15);
    CHECK(m.observe({14, 2'000'000, 100'000, 4000}));
    CHECK(m.metrics().ewma_gb_s == 17.5 && m.metrics().ewma_mhz == 4000);
    CHECK(m.observe({14, 5, 2, 3200}));
    CHECK(m.metrics().ewma_gb_s == 10 && m.metrics().ewma_mhz == 3600);
    CHECK(near(m.metrics().frequency_drift(), -0.10));
    CHECK(m.observe({14, 8, 1}));
    CHECK(m.metrics().mhz == 0 && m.metrics().ewma_mhz == 3600);
    CHECK(near(m.metrics().frequency_drift(), -0.10));
    CHECK(m.observe({14, 8, 1, 4600}));
    CHECK(m.metrics().peak_ewma_mhz == 4100 && m.metrics().frequency_drift() == 0);
    CHECK(m.metrics().samples == 5);
    m.reset();
    CHECK(m.metrics().samples == 0 && m.metrics().workers == 0);
    CHECK(m.observe({1, 1, 1, 100}));
    CHECK(m.metrics().ewma_mhz == 100);

    // Compare the recurrence with a weighted sum in extended precision.
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    Monitor reference_check(0.125);
    long double expected = 0;
    for (std::uint64_t i = 1; i <= 1000; ++i) {
        const auto bytes = max / i;
        const auto ns = i * i;
        const long double rate = static_cast<long double>(bytes) / ns;
        expected = i == 1 ? rate : 0.875L * expected + 0.125L * rate;
        CHECK(reference_check.observe({3, bytes, ns}));
        CHECK(near(reference_check.metrics().ewma_gb_s, static_cast<double>(expected), 2e-15));
    }
    Monitor immediate(1);
    CHECK(immediate.observe({1, max, 1}));
    CHECK(immediate.observe({1, 1, max}));
    CHECK(immediate.metrics().ewma_gb_s == 1.0 / static_cast<double>(max));
}

void invalid_input() {
    Monitor m;
    Controller c;
    CHECK(m.observe({16, 42, 1, 3000}));
    constexpr Round bad[] = {
        {0, 1, 1}, {16, 0, 1}, {16, 1, 0}, {16, 1, 1, nan_value},
        {16, 1, 1, inf}, {16, 1, 1, -1}, {14, 1, 1, 3000}
    };
    CHECK(bad[2].gb_per_second() == 0);
    for (const auto& r : bad) {
        CHECK(!m.observe(r));
        CHECK(c.observe(r) == Event::ignored);
    }
    CHECK(m.metrics().samples == 1 && m.metrics().ewma_mhz == 3000);
    for (int i = 0; i < 4; ++i) {
        CHECK(c.observe({16, 42, 1}) == Event::settling);
    }
    CHECK(c.metrics(16)->samples == 0 && c.metrics(15) == nullptr);
    for (const auto& r : bad) {
        CHECK(c.observe(r) == Event::ignored);
    }
    CHECK(c.metrics(16)->samples == 0);
    CHECK(c.observe({16, 42, 1}) == Event::sampled);
    CHECK(c.metrics(16)->samples == 1);
}

void configuration() {
    for (double bad : {0.0, -1.0, 1.1, inf, nan_value}) {
        invalid_argument([=] { Monitor m(bad); });
        invalid_argument([=] { Controller c(Policy{.alpha = bad}); });
        invalid_argument([=] { Controller c(Policy{.change_fraction = bad}); });
    }
    invalid_argument([] { Controller c(Policy{.measure_rounds = 0}); });
    invalid_argument([] { Controller c(Policy{.up_gain = -0.1}); });
    invalid_argument([] { Controller c(Policy{.down_loss = nan_value}); });
    invalid_argument([] { Controller c(Policy{.down_loss = 0.04}); });
    invalid_argument([] { Controller c(pair_counts, 14); });
    invalid_argument([] { Controller c({}, 0); });
    for (auto bad : {0u, 16u, 17u}) {
        const std::uint32_t list[] = {bad, 16};
        invalid_argument([&] { Controller c(list, 16); });
    }
    std::array<std::uint32_t, Controller::max_candidates + 1> large{};
    std::iota(large.begin(), large.end(), 1u);
    invalid_argument([&] { Controller c(large, 1); });
    Controller c{std::span(large).first(Controller::max_candidates), 1};
    large.fill(0);
    CHECK(c.workers() == 1 && c.metrics(Controller::max_candidates) != nullptr);

    constexpr std::uint32_t one[] = {std::numeric_limits<std::uint32_t>::max()};
    Controller singleton(one, one[0]);
    for (int i = 0; i < 1024; ++i) {
        const auto event = singleton.observe({one[0], 42, 1});
        CHECK(event == Event::settling || event == Event::sampled);
    }
    CHECK(singleton.phase() == Phase::steady);
    CHECK(singleton.metrics(one[0])->samples == 1020);
}

Event feed(Controller& c, std::uint64_t rate, double mhz = 0) {
    return c.observe({c.workers(), rate, 1, mhz});
}

void transitions() {
    const Policy p{.settle_rounds = 1, .measure_rounds = 2};
    Controller c(p);
    CHECK(feed(c, 1000) == Event::settling);
    CHECK(feed(c, 100) == Event::sampled);
    CHECK(feed(c, 100) == Event::probe_started);
    CHECK(c.workers() == 14 && c.best_workers() == 16 && c.phase() == Phase::probe);
    CHECK(c.observe({16, 1, 1}) == Event::ignored);
    CHECK(feed(c, 1) == Event::settling);
    CHECK(feed(c, 99) == Event::sampled);
    CHECK(feed(c, 99) == Event::committed);
    CHECK(c.best_workers() == 14 && c.phase() == Phase::baseline);
    CHECK(c.metrics(14)->ewma_gb_s == 99 && c.metrics(16)->ewma_gb_s == 100);
    CHECK(feed(c, 99) == Event::sampled);
    CHECK(feed(c, 99) == Event::probe_started);
    CHECK(c.workers() == 12);
    CHECK(feed(c, 1000) == Event::settling);
    CHECK(feed(c, 90) == Event::sampled);
    CHECK(feed(c, 90) == Event::probe_rejected);
    CHECK(c.workers() == 14 && c.best_workers() == 14);
    CHECK(feed(c, 99) == Event::settling);
    CHECK(feed(c, 99) == Event::sampled);
    CHECK(feed(c, 99) == Event::sampled);
    CHECK(c.phase() == Phase::steady);
    c.reset();
    CHECK(c.workers() == 16 && c.best_workers() == 16 && c.phase() == Phase::baseline);
    CHECK(c.metrics(14)->samples == 0 && c.metrics(16)->samples == 0);
    CHECK(feed(c, 100) == Event::settling);
}

void hysteresis() {
    const Policy p{.alpha = 1, .settle_rounds = 0, .measure_rounds = 3};
    const auto compare = [&](unsigned initial, unsigned a, unsigned b, unsigned last) {
        Controller c(pair_counts, initial, p);
        CHECK(feed(c, 100) == Event::sampled);
        CHECK(feed(c, 100) == Event::sampled);
        CHECK(feed(c, 100) == Event::probe_started);
        CHECK(feed(c, a) == Event::sampled);
        CHECK(feed(c, b) == Event::sampled);
        return feed(c, last);
    };
    CHECK(compare(12, 104, 104, 104) == Event::probe_rejected);
    CHECK(compare(12, 105, 105, 105) == Event::committed);
    CHECK(compare(16, 99, 99, 99) == Event::committed);
    CHECK(compare(16, 98, 98, 98) == Event::probe_rejected);
    CHECK(compare(12, 95, 96, 1000) == Event::probe_rejected); // only one vote
    CHECK(compare(12, 120, 120, 99) == Event::probe_rejected); // weak EWMA
    for (auto initial : pair_counts) {
        Controller c(pair_counts, initial, {.settle_rounds = 0, .recheck_rounds = 24});
        unsigned probes = 0;
        for (int i = 0; i < 10'000; ++i) {
            const auto event = feed(c, (c.workers() == 16 ? 1020 : 1000) + i % 7);
            probes += event == Event::probe_started;
            CHECK(c.best_workers() == initial);
        }
        CHECK(probes > 100);
    }
}

void baseline_stall() {
    // One preempted incumbent round must not make a slower neighbor look
    // better. Cover both directions and every possible position of the stall.
    for (auto initial : pair_counts) {
        for (unsigned stalled = 0; stalled < 12; ++stalled) {
            Controller c(pair_counts, initial, {.settle_rounds = 0});
            for (unsigned i = 0; i < 12; ++i) {
                (void)feed(c, i == stalled ? 1 : 100);
            }
            CHECK(c.phase() == Phase::probe);
            for (unsigned i = 0; i < 12; ++i) {
                (void)feed(c, 95);
            }
            CHECK(c.best_workers() == initial);
        }
    }
}

void late_clock() {
    Controller c(pair_counts, 16, {.settle_rounds = 0, .measure_rounds = 1,
                                   .recheck_rounds = 0, .change_rounds = 2});
    CHECK(feed(c, 100) == Event::probe_started);
    CHECK(feed(c, 90) == Event::probe_rejected);
    CHECK(feed(c, 100) == Event::sampled);
    CHECK(c.phase() == Phase::steady);
    CHECK(feed(c, 100, 4000) == Event::sampled);
    CHECK(feed(c, 100, 3200) == Event::sampled);
    CHECK(feed(c, 100, 3200) == Event::search_restarted);
}

void steady() {
    const Policy p{.settle_rounds = 0, .measure_rounds = 1,
                   .recheck_rounds = 0, .change_rounds = 3};
    Controller c(pair_counts, 16, p);
    CHECK(feed(c, 100, 4000) == Event::probe_started);
    CHECK(feed(c, 80, 3500) == Event::probe_rejected);
    CHECK(feed(c, 100, 4000) == Event::sampled);
    CHECK(c.phase() == Phase::steady);
    for (int i = 0; i < 1000; ++i) {
        CHECK(feed(c, i % 2 ? 70 : 130, 3600) == Event::sampled);
    }
    CHECK(feed(c, 100, 3500) == Event::sampled);
    CHECK(feed(c, 100, 3500) == Event::sampled);
    CHECK(feed(c, 100) == Event::sampled);
    CHECK(feed(c, 100, 3500) == Event::sampled);
    CHECK(feed(c, 100, 3500) == Event::sampled);
    CHECK(feed(c, 100, 3500) == Event::search_restarted);
    CHECK(c.phase() == Phase::baseline);
    CHECK(feed(c, 70) == Event::probe_started);
    CHECK(feed(c, 75) == Event::committed);
    CHECK(feed(c, 75) == Event::sampled);
    CHECK(c.phase() == Phase::steady);
    CHECK(feed(c, 60) == Event::sampled);
    CHECK(feed(c, 60) == Event::sampled);
    CHECK(feed(c, 60) == Event::search_restarted);
}

} // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    constexpr Test tests[] = {
        {"metrics", metrics}, {"invalid_input", invalid_input}, {"configuration", configuration},
        {"transitions", transitions}, {"hysteresis", hysteresis}, {"steady", steady},
        {"baseline_stall", baseline_stall}, {"late_clock", late_clock},
        {"simulator", simulator}, {"convergence", convergence}, {"thermal_shift", thermal_shift},
        {"bandwidth_plateau", bandwidth_plateau}, {"long_run", long_run}
    };
    for (const auto& test : tests) {
        if (argc == 2 && test.name == argv[1]) {
            test.run();
            return 0;
        }
    }
    std::fprintf(stderr, "Expected one known test name\n");
    return 1;
}
