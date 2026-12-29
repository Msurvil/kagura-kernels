#include "test_support.hpp"

#include <array>

int main() {
    ps::SchedulerConfig c;
    c.token_budget = 4;
    c.ttft_guard = 10ms;
    c.max_prefill_wait = 40ms;
    std::array requests{ps::RequestState({0ms, 100, 1, 40ms, 10ms}),
                        ps::RequestState({25ms, 5, 1, 1s, 10ms}),
                        ps::RequestState({25ms, 30, 1, 14ms, 10ms})};
    ps::DualSloScheduler scheduler(requests.size(), c);
    const auto first = [&](ps::Time now) {
        const auto step = scheduler.plan_next_step(now, requests);
        CHECK(step.allocations.size() == 1);
        CHECK(step.prefill_tokens == 4);
        return step.allocations[0].request_index;
    };

    CHECK(first(28ms) == 1); // Shortest remaining prompt.
    CHECK(first(29ms) == 2); // Exactly at the urgency threshold.
    CHECK(first(30ms) == 2); // Both urgent, earlier deadline wins.
    CHECK(first(40ms) == 0); // Hard wait threshold overrides urgency.
    requests[0].advance(ps::Work::Prefill, 4, 41ms);
    CHECK(first(41ms) == 2);
    requests[2].advance(ps::Work::Prefill, 4, 42ms);
    CHECK(first(65ms) == 1);
    requests[1].advance(ps::Work::Prefill, 4, 66ms);
    CHECK(first(82ms) == 0); // A partially served prompt also ages.

    std::array ties{requests[0], requests[0]};
    CHECK(scheduler.plan_next_step(90ms, ties).allocations[0].request_index == 0);
    // If both have waited equally long, urgency still wins over prompt size.
    std::array aged{ps::RequestState({0ms, 5, 1, 1s, 10ms}),
                    ps::RequestState({0ms, 20, 1, 45ms, 10ms})};
    CHECK(scheduler.plan_next_step(40ms, aged).allocations[0].request_index == 1);
}
