#include "test_support.hpp"
#include "preempt_sched/simulator.hpp"

#include <array>
#include <limits>

int main() {
    for (auto request : {ps::Request{-1us, 2, 1, 1ms, 1ms}, ps::Request{0us, 2, 0, 1ms, 1ms},
                         ps::Request{0us, 1, 1, 0us, 1ms}, ps::Request{0us, 1, 1, 1ms, -1us}}) {
        CHECK(test_support::throws([&] { ps::RequestState invalid(request); }));
    }
    const auto rejected = [](ps::SchedulerConfig c) {
        return test_support::throws([&] { ps::DualSloScheduler invalid(1, c); });
    };
    CHECK(rejected({.token_budget = 0}));
    CHECK(rejected({.fixed_chunk = 0}));
    CHECK(rejected({.step_overhead = -1us}));
    CHECK(rejected({.per_decode = 0us}));
    CHECK(rejected({.per_prefill = -1us}));
    CHECK(rejected({.ttft_guard = -1us}));
    CHECK(rejected({.max_prefill_wait = -1us}));
    CHECK(rejected({.itl_budget = 479us}));
    CHECK(rejected({.per_prefill = ps::Time::max()}));
    CHECK(rejected({.step_overhead = ps::Time::max()}));
    CHECK(test_support::throws([] {
        ps::DualSloScheduler invalid(1, {}, static_cast<ps::Policy>(99));
    }));

    const std::array request{ps::RequestState({0us, 1, 1, 1ms, 1ms})};
    ps::DualSloScheduler empty(0);
    CHECK(empty.plan_next_step(0us, {}).duration == 0us);
    CHECK(test_support::throws([&] { (void)empty.plan_next_step(0us, request); }));
    CHECK(test_support::throws([&] { (void)empty.plan_next_step(-1us, {}); }));

    constexpr auto maximum = std::numeric_limits<ps::Tokens>::max();
    const auto last = ps::Time::max();
    ps::SchedulerConfig c;
    c.token_budget = maximum;
    c.itl_budget = last;
    c.step_overhead = 0us;
    c.per_prefill = 1us;
    c.per_decode = 1us;
    const std::array huge{ps::Request{0us, maximum, 1, last, last}};
    const auto full = ps::simulate(huge, ps::Policy::AdaptiveDualSlo, c);
    CHECK(full.metrics.total_tokens == static_cast<std::uint64_t>(maximum) + 1);
    CHECK(full.metrics.elapsed == maximum * 1us + 1us);
    CHECK(full.metrics.steps == 2);
    const std::array edge{ps::Request{last - 2us, 1, 1, last, last},
                          ps::Request{last - 2us, 1, 1, last, last}};
    CHECK(test_support::throws<std::overflow_error>([&] {
        (void)ps::simulate(edge, ps::Policy::AdaptiveDualSlo, c);
    }));
    const auto exact = ps::simulate(std::span{edge}.first(1), ps::Policy::AdaptiveDualSlo, c);
    CHECK(exact.requests[0].ready_since() == last);
    CHECK(exact.metrics.elapsed == 2us);
}
