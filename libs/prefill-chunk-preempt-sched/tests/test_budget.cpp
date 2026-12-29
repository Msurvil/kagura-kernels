#include "test_support.hpp"

#include <array>
#include <vector>

int main() {
    ps::SchedulerConfig c;
    c.step_overhead = 3us;
    c.per_decode = 5us;
    c.per_prefill = 2us;
    // Compare integer sizing to a token-by-token reference, including overload.
    for (ps::Tokens decoders = 0; decoders <= 8; ++decoders) {
        std::vector<ps::RequestState> requests;
        requests.emplace_back(ps::Request{0us, 100, 1, 1s, 1s});
        for (ps::Tokens i = 0; i < decoders; ++i) {
            requests.emplace_back(ps::Request{0us, 0, 5, 1s, 1s});
        }
        for (c.token_budget = 1; c.token_budget <= 20; ++c.token_budget) {
            for (c.itl_budget = 8us; c.itl_budget <= 61us; c.itl_budget += 1us) {
                ps::DualSloScheduler scheduler(requests.size(), c);
                const auto plan = scheduler.plan_next_step(0us, requests);
                auto duration = c.step_overhead;
                ps::Tokens d = 0;
                ps::Tokens p = 0;
                while (d < decoders && d < c.token_budget && duration + 5us <= c.itl_budget) {
                    ++d;
                    duration += 5us;
                }
                while (d + p < c.token_budget && duration + 2us <= c.itl_budget) {
                    ++p;
                    duration += 2us;
                }
                CHECK(plan.decode_tokens == d);
                CHECK(plan.prefill_tokens == p);
                CHECK(plan.duration == duration);
                CHECK(plan.allocations.size() == d + (p != 0 ? 1u : 0u));
                for (ps::Tokens i = 0; i < d; ++i) {
                    CHECK((plan.allocations[i] == ps::Allocation{i + 1, ps::Work::Decode, 1}));
                }
                if (p > 0) {
                    CHECK((plan.allocations.back() == ps::Allocation{0, ps::Work::Prefill, p}));
                }
            }
        }
    }

    c.token_budget = 20;
    c.itl_budget = 60us;
    std::array requests{ps::RequestState({0us, 0, 4, 1s, 35us}),
                        ps::RequestState({0us, 0, 4, 1s, 24us}),
                        ps::RequestState({0us, 90, 1, 1s, 1s})};
    requests[0].advance(ps::Work::Decode, 1, 6us);
    requests[1].advance(ps::Work::Decode, 1, 10us);
    const auto before = requests;
    ps::DualSloScheduler scheduler(requests.size(), c);
    const auto plan = scheduler.plan_next_step(15us, requests);
    CHECK(plan.decode_tokens == 2);
    CHECK(plan.prefill_tokens == 3);
    CHECK(plan.duration == 19us);
    CHECK(requests == before);
    const auto late = scheduler.plan_next_step(40us, requests);
    CHECK(late.decode_tokens == 2);
    CHECK(late.prefill_tokens == 0);
    CHECK(late.duration == 13us);
}
