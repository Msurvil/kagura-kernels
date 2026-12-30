#include "support.hpp"
#include "../bench/simulation.hpp"

namespace pr = prefix_router;

int main() {
    // Two shared prompts save two tokens in the first batch (6 misses).
    // Job 3 waits three ms and then hits all four tokens. Job 4 arrives idle.
    const std::array<simulation::Sample, 4> trace{{
        {0, 9, 0, {1, 2, 3, 4}},
        {0, 2, 0, {1, 2, 5, 6}},
        {1, 4, 0, {1, 2, 3, 4}},
        {15, 1, 0, {8, 9, 10, 11}}
    }};
    pr::PrefixBatchRouter router(test::config(pr::Policy::FCFS));
    const auto report = simulation::run(trace, router, 2, 2);
    CHECK(report.saved_percent == 37.5 && report.hit_percent == 50);
    CHECK(report.stats.reused_tokens == 6 && report.stats.prompt_tokens == 16);
    CHECK(report.stats.max_observed_wait_ms == 3);
    CHECK(report.p50_ms == 4 && report.p99_ms == 4);

    std::vector<simulation::Sample> distinct(100, {0, 0, 0, {}});
    pr::PrefixBatchRouter many({pr::Policy::FCFS, 100, 0, 0});
    const auto quantiles = simulation::run(distinct, many, 1, 1);
    CHECK(quantiles.p50_ms == 50 && quantiles.p99_ms == 99);
    CHECK(quantiles.hit_percent == 0 && quantiles.saved_percent == 0);
    return 0;
}
