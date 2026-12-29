#include "test_support.hpp"
#include "preempt_sched/simulator.hpp"

#include <vector>

int main() {
    ps::SchedulerConfig c;
    c.token_budget = 1;
    c.step_overhead = 0us;
    c.per_decode = 1us;
    c.per_prefill = 1us;
    c.itl_budget = 1us;
    const std::vector<ps::Request> decoders(9, {0us, 0, 100, 9us, 9us});
    const auto saturated = ps::simulate(decoders, ps::Policy::AdaptiveDualSlo, c);
    CHECK(saturated.metrics.requests_meeting_slos == 9);
    for (std::size_t i = 0; i < decoders.size(); ++i) {
        const auto& r = saturated.requests[i];
        CHECK(r.ttft() == ps::Time{i + 1});
        CHECK(r.max_itl() == 9us);
        CHECK(r.ready_since() == 891us + r.ttft());
    }

    // A fresh short prompt arrives every step while a decoder stays busy.
    // After three bypasses the long prompt must get the next free slot.
    c.token_budget = 3;
    c.itl_budget = 3us;
    c.max_prefill_wait = 9us;
    c.ttft_guard = 0us;
    std::vector<ps::Request> stream{{0us, 0, 100, 3us, 3us}, {0us, 40, 3, 1s, 3us}};
    for (int i = 0; i < 100; ++i) {
        stream.push_back({i * 3us, 2, 1, 1s, 3us});
    }
    std::vector<ps::RequestState> states;
    for (auto r : stream) {
        states.emplace_back(r);
    }
    ps::DualSloScheduler scheduler(states.size(), c);
    for (int i = 0; i < 100; ++i) {
        const auto step = scheduler.plan_next_step(i * 3us, states);
        CHECK(step.duration == 3us);
        CHECK(step.allocations.front().request_index == 0);
        for (const auto& op : step.allocations) {
            states[op.request_index].advance(op.work, op.tokens, (i + 1) * 3us);
        }
        if (i == 2) {
            CHECK(states[1].prompt_remaining() == 40);
        } else if (i == 3) {
            CHECK(states[1].prompt_remaining() == 39);
        }
    }
    CHECK(states[0].met_slos());
    CHECK(states[1].prompt_remaining() < 39);

    for (auto policy : {ps::Policy::PrefillFirst, ps::Policy::DecodeFirstFixedChunk,
                        ps::Policy::AdaptiveDualSlo}) {
        const auto drained = ps::simulate(stream, policy, c);
        CHECK(drained.metrics.total_tokens == 443);
        for (const auto& r : drained.requests) {
            CHECK(r.state() == ps::State::Completed);
        }
    }
}
