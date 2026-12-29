#include "test_support.hpp"
#include "preempt_sched/simulator.hpp"

#include <array>
#include <cmath>
#include <vector>

int main() {
    ps::SchedulerConfig c;
    c.token_budget = 4;
    c.step_overhead = 1us;
    c.per_decode = 3us;
    c.per_prefill = 2us;
    c.itl_budget = 12us;
    // The third request in input order arrives during the first prefill.
    const std::array workload{ps::Request{150us, 1, 1, 6us, 10us},
                              ps::Request{100us, 3, 3, 14us, 7us},
                              ps::Request{103us, 0, 2, 11us, 7us}};
    const auto result = ps::simulate(workload, ps::Policy::AdaptiveDualSlo, c);
    const auto& m = result.metrics;
    // Completions at 107, 114, 121, 125, then idle, 153 and 157 us.
    CHECK(m.total_tokens == 10 && m.steps == 6);
    CHECK(m.elapsed == 57us);
    CHECK(result.requests[0].ready_since() == 157us);
    CHECK(result.requests[1].ready_since() == 125us);
    CHECK(result.requests[2].ready_since() == 121us);
    CHECK(m.ttft_p50 == 11us && m.ttft_p99 == 14us);
    CHECK(m.itl_p50 == 7us && m.itl_p99 == 7us);
    CHECK(m.requests_meeting_slos == 2);
    CHECK(std::abs(m.slo_attainment_percent - 200.0 / 3.0) < 1e-12);
    CHECK(std::abs(m.tokens_per_second - 10'000'000.0 / 57.0) < 1e-8);

    c.token_budget = 1;
    c.step_overhead = 0us;
    c.per_decode = 1us;
    const std::vector<ps::Request> simultaneous(100, {0us, 0, 1, 50us, 1us});
    const auto ranks = ps::simulate(simultaneous, ps::Policy::AdaptiveDualSlo, c).metrics;
    CHECK(ranks.ttft_p50 == 50us && ranks.ttft_p99 == 99us);
    CHECK(ranks.itl_p50 == 0us && ranks.itl_p99 == 0us);
    CHECK(ranks.slo_attainment_percent == 50.0);
    CHECK(ps::simulate({}) == ps::SimulationResult{});
}
