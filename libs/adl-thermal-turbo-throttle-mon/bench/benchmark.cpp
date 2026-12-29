// SPDX-License-Identifier: MIT
#include <adl/thermal_simulator.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <string_view>

int run_live();

namespace {
using namespace adl::thermal;
using Clock = std::chrono::steady_clock;

enum class Scenario { steady, periodic, changing };

// Precompute samples for every candidate so a timed iteration can follow the
// controller's actual decision without measuring simulator or timer overhead.
struct Trace {
    std::array<std::array<Round, 256>, 3> samples{};

    explicit Trace(Scenario scenario) {
        for (unsigned i = 0; i < samples.size(); ++i) {
            Simulator sim({}, i + 1);
            for (unsigned j = 0; j < samples[i].size(); ++j) {
                if (scenario == Scenario::changing && j % 128 == 0) {
                    sim.set_profile({.droop_mhz = j ? 175.0 : 0.0});
                }
                samples[i][j] = sim.next(12 + i * 2);
            }
        }
    }
};

struct Counts {
    unsigned probes = 0;
    unsigned commits = 0;
    unsigned checksum = 0;
};

Counts replay(Controller& c, const Trace& trace, unsigned iterations) {
    Counts totals;
    for (unsigned i = 0; i < iterations; ++i) {
        const auto index = (c.workers() - 12) / 2;
        const auto event = c.observe(trace.samples[index][i % 256]);
        totals.probes += event == Event::probe_started;
        totals.commits += event == Event::committed;
        totals.checksum += c.best_workers();
    }
    return totals;
}

bool measure(Scenario scenario, const char* label) {
    constexpr unsigned iterations = 1u << 20;
    const Trace trace(scenario);
    Policy p;
    if (scenario == Scenario::steady) {
        p.recheck_rounds = 0;
    }
    Controller c(p);
    (void)replay(c, trace, 8192);
    Counts last;
    std::array<double, 11> times{};
    for (double& ns : times) {
        const auto begin = Clock::now();
        last = replay(c, trace, iterations);
        const auto elapsed = Clock::now() - begin;
        ns = std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
    }
    std::sort(times.begin(), times.end());
    const double median = times[times.size() / 2];
    std::printf("%-10s  median %6.2f ns/round  min %6.2f  probes %u  commits %u  checksum %u\n",
                label, median, times.front(), last.probes, last.commits, last.checksum);
    const bool expected = scenario == Scenario::steady ? last.probes == 0 :
                          scenario == Scenario::periodic ? last.probes > 0 && last.commits == 0 :
                                                          last.commits > 0;
    if (!expected) {
        std::fprintf(stderr, "Trace did not exercise the expected decisions\n");
    }
    return expected && median < 50.0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--live") {
        return run_live();
    }
    const bool check = argc == 2 && std::string_view(argv[1]) == "--check";
    if (argc != 1 && !check) {
        std::fprintf(stderr, "Usage: thermal_bench [--check | --live]\n");
        return 2;
    }
    std::puts("Controller, 11 batches of 1048576 rounds each (last batch counts)");
    const bool steady = measure(Scenario::steady, "steady");
    const bool periodic = measure(Scenario::periodic, "periodic");
    const bool changing = measure(Scenario::changing, "changing");
    return check && !(steady && periodic && changing) ? 1 : 0;
}
