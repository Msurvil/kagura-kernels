#include "check.hpp"
#include "../bench/workload.hpp"

int main() {
    // Hand-check token and time accounting on both rejection and full acceptance.
    workload::Trace trace{};
    trace[0].accepted = true;
    trace[1].accepted = true;
    trace[3].accepted = true;
    workload::Throughput tally;
    tally.add(trace, 4, {});
    CHECK(tally.tokens == 3 && tally.drafted == 4);
    CHECK(test::close(tally.milliseconds, 1.52));
    tally.add(trace, 2, {});
    CHECK(tally.tokens == 6 && tally.drafted == 6);
    CHECK(test::close(tally.tokens_per_second(), 6000 / 2.76));

    workload::CalibrationError error;
    error.record(0.55, true);
    error.record(0.55, false);
    error.record(1.0, false);
    CHECK(error.count == 3 && test::close(error.absolute_error(), 1.1));

    for (const auto seed : {workload::seed, 7u, 12345u}) {
        const auto result = workload::replay(4000, seed);
        const auto repeat = workload::replay(4000, seed);
        CHECK(result.adaptive.tokens == repeat.adaptive.tokens);
        CHECK(result.adaptive.drafted == repeat.adaptive.drafted);
        CHECK(result.adaptive.milliseconds == repeat.adaptive.milliseconds);
        CHECK(result.online_ece == repeat.online_ece);
        CHECK(result.online_ece < result.raw_ece);
        CHECK(result.observations >= 12000 && result.observations <= result.adaptive.drafted);
        for (const auto& baseline : result.fixed) {
            CHECK(result.adaptive.tokens_per_second() > baseline.tokens_per_second());
        }
    }
}
