// SPDX-License-Identifier: MIT
#include "check.hpp"

#include <adl/thermal_simulator.hpp>

#include <limits>
#include <numeric>

using namespace adl::thermal;

namespace {

constexpr std::uint32_t counts[] = {12, 14, 16};

unsigned settle(Controller& c, Simulator& sim) {
    unsigned rounds = 0;
    while (c.phase() != Phase::steady && rounds < 256) {
        CHECK(c.observe(sim.next(c.workers())) != Event::ignored);
        ++rounds;
    }
    CHECK(c.phase() == Phase::steady && c.workers() == c.best_workers());
    return rounds;
}

} // namespace

void simulator() {
    Simulator sim({.jitter = 0.0});
    const auto first = sim.next(16);
    CHECK(first.mhz == 3520 && first.bytes == 56'320'000 && first.elapsed_ns == 1'000'000);
    CHECK(sim.next(16).mhz == 3280);
    CHECK(sim.next(12).mhz == 3640);
    sim.set_profile({.response = 1, .bandwidth_gb_s = 40, .jitter = 0});
    const auto capped = sim.next(14);
    CHECK(capped.mhz == 3760 && capped.gb_per_second() == 40);
    CHECK(sim.next(std::numeric_limits<std::uint32_t>::max()).mhz == 1200);
    invalid_argument([&] { (void)sim.next(0); });
    invalid_argument([&] { sim.set_profile({.turbo_mhz = 1000}); });
    invalid_argument([&] { sim.set_profile({.response = 0}); });
    invalid_argument([&] { sim.set_profile({.jitter = 1}); });
    invalid_argument([&] { sim.set_profile({.bytes_per_cycle = -1}); });
    invalid_argument([&] { sim.set_profile({.bandwidth_gb_s = std::numeric_limits<double>::infinity()}); });
    CHECK(sim.next(16).gb_per_second() == 40); // last valid profile is intact

    sim.set_profile({});
    sim.reset(0);
    Simulator replay({}, 0);
    Simulator other({}, 1);
    CHECK(other.next(16).bytes != sim.next(16).bytes);
    sim.reset(0);
    for (unsigned i = 0; i < 4096; ++i) {
        const auto a = sim.next(counts[i % 3]);
        const auto b = replay.next(counts[i % 3]);
        CHECK(a.mhz == b.mhz && a.bytes == b.bytes && a.valid());
        CHECK(near(a.gb_per_second(), a.workers * a.mhz / 1000, 0.005));
    }
}

void convergence() {
    struct Case {
        double droop;
        unsigned optimum;
    };
    constexpr Case cases[] = {{0, 16}, {60, 14}, {175, 12}};
    for (auto [droop, optimum] : cases) {
        for (auto start : counts) {
            for (unsigned seed = 0; seed < 64; ++seed) {
                Controller c(counts, start);
                Simulator sim({.droop_mhz = droop}, seed);
                CHECK(settle(c, sim) <= 80);
                CHECK(c.best_workers() == optimum);
                for (unsigned i = 0; i < 2000; ++i) {
                    CHECK(c.observe(sim.next(c.workers())) != Event::committed);
                    CHECK(c.best_workers() == optimum);
                }
            }
        }
    }
}

void thermal_shift() {
    Simulator sim({.droop_mhz = 0});
    Controller c;
    settle(c, sim);
    CHECK(c.best_workers() == 16);
    sim.set_profile({.droop_mhz = 60});
    unsigned delay = 0;
    do {
        ++delay;
        CHECK(delay <= 8);
    } while (c.observe(sim.next(c.workers())) != Event::search_restarted);
    CHECK(c.metrics(16)->frequency_drift() < -0.10);
    CHECK(settle(c, sim) <= 80);
    CHECK(c.best_workers() == 14);
    CHECK(c.metrics(14)->ewma_mhz > c.metrics(16)->ewma_mhz);

    sim.set_profile({.droop_mhz = 175});
    for (int i = 0; i < 128; ++i) {
        (void)c.observe(sim.next(c.workers()));
    }
    CHECK(c.best_workers() == 12 && c.phase() == Phase::steady);
    // The 12-worker clock and throughput are unchanged by cooling. Only the
    // periodic recheck can discover renewed scaling at 14 and 16 workers.
    sim.set_profile({.droop_mhz = 0});
    for (int i = 0; i < 360; ++i) {
        (void)c.observe(sim.next(c.workers()));
    }
    CHECK(c.best_workers() == 16 && c.phase() == Phase::steady);
}

void bandwidth_plateau() {
    for (auto start : counts) {
        Simulator sim({.droop_mhz = 0, .bandwidth_gb_s = 45}, 123);
        Controller c(counts, start);
        settle(c, sim);
        CHECK(c.best_workers() == 12);
        unsigned probes = 0;
        for (int i = 0; i < 10'000; ++i) {
            probes += c.observe(sim.next(c.workers())) == Event::probe_started;
            CHECK(c.best_workers() == 12);
        }
        CHECK(probes > 20 && probes < 40);
        CHECK(near(c.metrics(12)->ewma_gb_s, 45, 0.005));
    }
}

void long_run() {
    // Exercise both ends of the array, search reversals, and single-sample
    // windows. The supplied rates have a known, moving, unimodal optimum.
    std::array<std::uint32_t, Controller::max_candidates> list{};
    std::iota(list.begin(), list.end(), 1u);
    const Policy p{.settle_rounds = 0, .measure_rounds = 1, .recheck_rounds = 17};
    Controller c(list, 1, p);
    for (unsigned epoch = 0; epoch < 1000; ++epoch) {
        const unsigned peak = (epoch * 31) % list.size() + 1;
        for (int i = 0; i < 100; ++i) {
            const auto active = c.workers();
            CHECK(active >= 1 && active <= list.size());
            const auto distance = active > peak ? active - peak : peak - active;
            const std::uint64_t rate = std::uint64_t{1} << (list.size() - distance);
            CHECK(c.observe({active, rate, 1}) != Event::ignored);
        }
        CHECK(c.best_workers() == peak);
    }
}
