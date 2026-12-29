#include "check.hpp"
#include "ddr5/tuner.hpp"

#include <atomic>
#include <cmath>
#include <stdexcept>

using namespace ddr5;

int main() {
    PrefetchSweepConfig config;
    config.working_sets = {{Tier::L1, 64}, {Tier::L2, 65 * 64}, {Tier::L3, 8192}, {Tier::DRAM, 16384}};
    config.hints = {Hint::T0, Hint::NONE};
    config.distances = {0, 2, 64};
    config.samples = 2;
    config.row_bytes = 3 * line_bytes;
    config.min_sample_bytes = 1;
    const PrefetchAutotuner tuner(config);
    expect_throw<std::invalid_argument>([&] { tuner.sweep({0, {}}); });
    // Setup failures must release every worker, including those already at a barrier.
    expect_throw<std::runtime_error>([&] {
        tuner.sweep({2, [](std::size_t i) {
            if (i == 1) throw std::runtime_error("worker failed");
        }});
    });
    expect_throw<std::runtime_error>([&] {
        tuner.sweep({1, [](std::size_t) { throw std::runtime_error("all failed"); }});
    });
    for (auto count : {1u, 2u}) {
        std::atomic<unsigned> calls{0};
        const auto results = tuner.sweep({count, [&](std::size_t i) {
            CHECK(i < count);
            ++calls;
        }});
        CHECK(results.size() == 12);
        CHECK(calls == 12 * count);
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            CHECK(r.pattern == config.patterns[i % 3]);
            CHECK(r.working_set.bytes == config.working_sets[i / 3].bytes);
            CHECK(r.measurements.size() == 6);
            if (r.working_set.bytes == 64) CHECK(r.best.choice == Prefetch{});
            CHECK(r.predicted_ns_per_line >= r.best.ns_per_line);
            CHECK(r.best.ns_per_line > 0 && std::isfinite(r.best.ns_per_line));
            for (auto m : r.measurements) CHECK(m.ns_per_line >= r.best.ns_per_line);
        }
    }
}
