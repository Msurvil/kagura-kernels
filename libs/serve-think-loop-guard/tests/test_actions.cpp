#include "check.hpp"
#include "think_loop/think_loop.hpp"

#include <array>

int main() {
    using namespace think_loop;
    constexpr std::array<TokenId, 2> close{8, 9};
    auto sample = [](Phase phase) -> TokenId {
        return phase == Phase::Reasoning ? 7 : 42;
    };
    for (const auto action : {LoopAction::SoftPenalty, LoopAction::ForceExitThinking,
                              LoopAction::StopWithReason}) {
        ThinkBudgetController budget(10, {6, 1}, close);
        LoopGuard guard({256, 2, 3, action});
        const auto first = guard.observe_token(*budget.next(sample));
        CHECK(!first);
        CHECK(first.action == LoopAction::None);
        const auto event = guard.observe_token(*budget.next(sample));
        CHECK(event.action == action);
        CHECK(event.reason == LoopReason::PeriodicSuffix);
        CHECK(event.period == 1);
        unsigned penalty = 0;
        const auto stop = think_loop::apply_action(event, budget, [&](LoopEvent e) {
            penalty += e.period;
        });
        CHECK(penalty == (action == LoopAction::SoftPenalty ? 1U : 0U));
        CHECK(stop == (action == LoopAction::StopWithReason ?
                       LoopReason::PeriodicSuffix : LoopReason::None));
        if (action == LoopAction::ForceExitThinking) {
            CHECK(budget.next(sample) == 8);
            CHECK(budget.next(sample) == 9);
            CHECK(budget.next(sample) == 42);
            CHECK(budget.close_reason() == CloseReason::Requested);
            CHECK(budget.think_tokens() == 2);
        } else {
            CHECK(budget.phase() == Phase::Reasoning);
        }
        guard.reset();
        CHECK(!guard.observe_token(1, "The light is still on.\n"));
        CHECK(!guard.observe_token(2, "The light is still off.\n"));
        const auto duplicate = guard.observe_token(3, "The light is still on.\n");
        CHECK(duplicate.reason == LoopReason::NearDuplicate);
        CHECK(duplicate.action == action);
        const auto reason = think_loop::apply_action(duplicate, budget, [&](LoopEvent e) {
            CHECK(e.reason == LoopReason::NearDuplicate);
            ++penalty;
        });
        CHECK(penalty == (action == LoopAction::SoftPenalty ? 2U : 0U));
        CHECK(reason == (action == LoopAction::StopWithReason ?
                         LoopReason::NearDuplicate : LoopReason::None));
    }
    return 0;
}
