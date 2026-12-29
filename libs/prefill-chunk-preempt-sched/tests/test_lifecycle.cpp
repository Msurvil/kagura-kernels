#include "test_support.hpp"

#include <array>

int main() {
    std::array requests{ps::RequestState({10ms, 5, 3, 9ms, 2ms})};
    auto& r = requests[0];
    ps::SchedulerConfig c;
    c.token_budget = 2;
    ps::DualSloScheduler scheduler(requests.size(), c);
    CHECK(r.state() == ps::State::QueuedPrefill);
    CHECK(!r.met_slos());
    CHECK(scheduler.plan_next_step(9ms, requests).allocations.empty());
    CHECK(test_support::throws([&] { r.advance(ps::Work::Decode, 1, 11ms); }));
    CHECK(test_support::throws([&] { r.advance(ps::Work::Prefill, 6, 11ms); }));
    CHECK(test_support::throws([&] { r.advance(ps::Work::Prefill, 2, 10ms); }));
    CHECK(r.prompt_remaining() == 5);

    for (int i = 0; i < 3; ++i) {
        const auto step = scheduler.plan_next_step(10ms + i * 2ms, requests);
        CHECK(step.allocations.size() == 1);
        CHECK(step.prefill_tokens == (i == 2 ? 1u : 2u));
        CHECK(step.decode_tokens == 0);
        r.advance(step.allocations[0].work, step.allocations[0].tokens, 12ms + i * 2ms);
        CHECK(r.state() == (i == 2 ? ps::State::ActiveDecode : ps::State::ChunkingPrefill));
    }
    CHECK(r.ready_since() == 16ms);
    CHECK(test_support::throws([&] { r.advance(ps::Work::Decode, 2, 19ms); }));
    CHECK(test_support::throws([&] { r.advance(ps::Work::Prefill, 1, 19ms); }));
    r.advance(ps::Work::Decode, 1, 19ms);
    CHECK(r.ttft() == 9ms);
    CHECK(r.max_itl() == 0us);
    r.advance(ps::Work::Decode, 1, 21ms);
    r.advance(ps::Work::Decode, 1, 22ms);
    CHECK(r.state() == ps::State::Completed);
    CHECK(r.decode_remaining() == 0);
    CHECK(r.max_itl() == 2ms);
    CHECK(r.met_slos());
    CHECK(test_support::throws([&] { r.advance(ps::Work::Decode, 1, 23ms); }));
    CHECK(scheduler.plan_next_step(30ms, requests).allocations.empty());

    ps::RequestState decoder({0ms, 0, 3, 2ms, 1ms});
    CHECK(decoder.state() == ps::State::ActiveDecode);
    decoder.advance(ps::Work::Decode, 1, 1ms);
    decoder.advance(ps::Work::Decode, 1, 3ms);
    decoder.advance(ps::Work::Decode, 1, 4ms);
    CHECK(!decoder.met_slos());
}
