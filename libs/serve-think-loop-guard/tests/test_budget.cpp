#include "check.hpp"
#include "think_loop/think_budget.hpp"

#include <array>
#include <cstdint>

int main() {
    using namespace think_loop;
    std::array<TokenId, 2> closing{90, 91};
    ThinkBudgetController budget(10, {3, 2}, closing);
    closing.fill(99); // The controller must own its closing sequence.
    int samples = 0;
    auto sampler = [&samples](Phase phase) -> TokenId {
        CHECK(phase != Phase::ClosingThink);
        ++samples;
        return phase == Phase::Reasoning ? 1 : 2;
    };

    CHECK(budget.phase() == Phase::Reasoning);
    for (int i = 0; i < 3; ++i) {
        CHECK(budget.next(sampler) == 1);
    }
    CHECK(budget.phase() == Phase::ClosingThink);
    CHECK(budget.think_tokens() == 3);
    CHECK(budget.close_reason() == CloseReason::ThinkLimit);
    CHECK(budget.next(sampler) == 90);
    budget.finish_reasoning();
    CHECK(budget.phase() == Phase::ClosingThink);
    CHECK(budget.next(sampler) == 91);
    CHECK(samples == 3);
    CHECK(budget.phase() == Phase::Answering);
    CHECK(budget.remaining_tokens() == 5);
    budget.finish_reasoning();
    CHECK(budget.close_reason() == CloseReason::ThinkLimit);
    for (int i = 0; i < 5; ++i) {
        CHECK(budget.next(sampler) == 2);
    }
    CHECK(!budget.next(sampler));
    CHECK(samples == 8);

    budget.reset(6);
    CHECK(budget.close_reason() == CloseReason::None);
    CHECK(budget.think_tokens() == 0);
    CHECK(budget.next(sampler) == 1);
    CHECK(budget.next(sampler) == 1);
    CHECK(budget.close_reason() == CloseReason::AnswerReserve);
    CHECK(budget.next(sampler) == 90);
    CHECK(budget.next(sampler) == 91);
    CHECK(budget.remaining_tokens() == 2);
    CHECK(budget.next(sampler) == 2);
    CHECK(budget.next(sampler) == 2);
    CHECK(!budget.next(sampler));

    budget.reset(100);
    budget.finish_reasoning();
    CHECK(budget.close_reason() == CloseReason::Requested);
    CHECK(budget.next(sampler) == 90);
    CHECK(budget.next(sampler) == 91);
    CHECK(budget.next(sampler) == 2);
    return 0;
}
