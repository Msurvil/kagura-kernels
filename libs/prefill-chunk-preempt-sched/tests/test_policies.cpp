#include "test_support.hpp"
#include "preempt_sched/simulator.hpp"

#include <array>

int main() {
    ps::SchedulerConfig c;
    c.token_budget = 12;
    c.fixed_chunk = 4;
    c.step_overhead = 1ms;
    c.per_decode = 1ms;
    c.per_prefill = 1ms;
    c.itl_budget = 8ms;
    const std::array requests{ps::RequestState({0ms, 30, 1, 1s, 8ms}),
                              ps::RequestState({0ms, 0, 4, 1s, 8ms}),
                              ps::RequestState({1ms, 2, 1, 1s, 8ms}),
                              ps::RequestState({1ms, 0, 4, 1s, 8ms})};
    ps::DualSloScheduler prefill(requests.size(), c, ps::Policy::PrefillFirst);
    ps::DualSloScheduler fixed(requests.size(), c, ps::Policy::DecodeFirstFixedChunk);
    ps::DualSloScheduler adaptive(requests.size(), c, ps::Policy::AdaptiveDualSlo);
    const auto a = prefill.plan_next_step(1ms, requests);
    CHECK(a.duration == 13ms);
    CHECK(a.allocations.size() == 1);
    CHECK((a.allocations[0] == ps::Allocation{0, ps::Work::Prefill, 12}));

    const auto b = fixed.plan_next_step(1ms, requests);
    CHECK(b.duration == 9ms);
    CHECK(b.decode_tokens == 2 && b.prefill_tokens == 6);
    CHECK(b.allocations.size() == 4);
    CHECK((b.allocations[0] == ps::Allocation{1, ps::Work::Decode, 1}));
    CHECK((b.allocations[1] == ps::Allocation{3, ps::Work::Decode, 1}));
    CHECK((b.allocations[2] == ps::Allocation{0, ps::Work::Prefill, 4}));
    CHECK((b.allocations[3] == ps::Allocation{2, ps::Work::Prefill, 2}));

    const auto d = adaptive.plan_next_step(1ms, requests);
    CHECK(d.duration == 8ms);
    CHECK(d.decode_tokens == 2 && d.prefill_tokens == 5);
    CHECK(d.allocations.size() == 4);
    CHECK(d.allocations[0] == b.allocations[0]);
    CHECK(d.allocations[1] == b.allocations[1]);
    CHECK((d.allocations[2] == ps::Allocation{2, ps::Work::Prefill, 2}));
    CHECK((d.allocations[3] == ps::Allocation{0, ps::Work::Prefill, 3}));

    const std::array mixed{ps::Request{0ms, 0, 5, 8ms, 8ms},
                           ps::Request{0ms, 24, 1, 100ms, 8ms},
                           ps::Request{0ms, 24, 1, 100ms, 8ms},
                           ps::Request{0ms, 2, 1, 20ms, 8ms}};
    const auto protected_run = ps::simulate(mixed, ps::Policy::AdaptiveDualSlo, c);
    CHECK(protected_run.metrics.requests_meeting_slos == mixed.size());
    CHECK(protected_run.requests[0].max_itl() == 8ms);
    CHECK(protected_run.requests[3].ttft() == 16ms);
    for (auto policy : {ps::Policy::PrefillFirst, ps::Policy::DecodeFirstFixedChunk}) {
        const auto baseline = ps::simulate(mixed, policy, c);
        CHECK(baseline.metrics.requests_meeting_slos < mixed.size());
    }
}
