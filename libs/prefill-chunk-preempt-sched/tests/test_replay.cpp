#include "test_support.hpp"
#include "preempt_sched/simulator.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

int main() {
    std::minstd_rand random(739);
    for (int trial = 0; trial < 16; ++trial) {
        std::vector<ps::Request> workload;
        std::uint64_t expected_tokens = 0;
        for (int i = 0; i < 32; ++i) {
            const auto prompt = static_cast<ps::Tokens>(random() % 65);
            const auto decode = static_cast<ps::Tokens>(1 + random() % 13);
            workload.push_back({ps::Time{random() % 301}, prompt, decode,
                                ps::Time{1 + random() % 400}, ps::Time{1 + random() % 75}});
            expected_tokens += prompt + decode;
        }
        ps::SchedulerConfig c;
        c.token_budget = static_cast<ps::Tokens>(1 + random() % 32);
        c.fixed_chunk = static_cast<ps::Tokens>(1 + random() % 20);
        c.step_overhead = 2us;
        c.per_decode = 3us;
        c.per_prefill = 2us;
        c.itl_budget = ps::Time{5 + random() % 60};
        c.max_prefill_wait = 80us;
        c.ttft_guard = 25us;

        for (const auto policy : {ps::Policy::PrefillFirst, ps::Policy::DecodeFirstFixedChunk,
                                  ps::Policy::AdaptiveDualSlo}) {
            const auto result = ps::simulate(workload, policy, c);
            CHECK(result == ps::simulate(workload, policy, c));
            CHECK(result.metrics.total_tokens == expected_tokens);
            CHECK(result.metrics.steps <= expected_tokens);

            ps::DualSloScheduler scheduler(workload.size(), c, policy);
            std::vector<ps::RequestState> states;
            for (const auto& r : workload) {
                states.emplace_back(r);
            }
            auto now = 0us;
            for (std::uint64_t i = 0; i < result.metrics.steps; ++i) {
                auto earliest = ps::Time::max();
                for (const auto& state : states) {
                    if (state.state() != ps::State::Completed) {
                        earliest = std::min(earliest, state.ready_since());
                    }
                }
                now = std::max(now, earliest);
                const auto plan = scheduler.plan_next_step(now, states);
                CHECK(!plan.allocations.empty());
                const std::vector<ps::Allocation> copy(plan.allocations.begin(), plan.allocations.end());
                const auto replay = scheduler.plan_next_step(now, states);
                CHECK(std::equal(copy.begin(), copy.end(), replay.allocations.begin(),
                                 replay.allocations.end()));
                CHECK(plan.duration == replay.duration);
                ps::Tokens d = 0;
                ps::Tokens p = 0;
                std::array<bool, 32> seen{};
                for (const auto& op : copy) {
                    CHECK(op.request_index < states.size() && !seen[op.request_index]);
                    seen[op.request_index] = true;
                    auto& r = states[op.request_index];
                    CHECK(r.ready_since() <= now);
                    CHECK(op.tokens > 0 && op.tokens <= c.token_budget - d - p);
                    if (op.work == ps::Work::Decode) {
                        CHECK(op.tokens == 1);
                        CHECK(policy == ps::Policy::PrefillFirst || p == 0);
                        ++d;
                    } else {
                        CHECK(op.tokens <= r.prompt_remaining());
                        CHECK(policy != ps::Policy::DecodeFirstFixedChunk || op.tokens <= c.fixed_chunk);
                        p += op.tokens;
                    }
                    r.advance(op.work, op.tokens, now + plan.duration);
                }
                CHECK(d == plan.decode_tokens && p == plan.prefill_tokens);
                CHECK(plan.duration == c.step_overhead + d * c.per_decode + p * c.per_prefill);
                CHECK(policy != ps::Policy::AdaptiveDualSlo || plan.duration <= c.itl_budget);
                now += plan.duration;
            }
            CHECK(states == result.requests);
        }
    }
}
