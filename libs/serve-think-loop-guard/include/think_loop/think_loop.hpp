#pragma once

#include "think_loop/loop_guard.hpp"
#include "think_loop/think_budget.hpp"

#include <utility>

namespace think_loop {

// Apply an event before sampling again. Only a stop request returns a reason.
// The host owns logits and chooses how to penalize the reported suffix.
template<class Penalty>
[[nodiscard]] LoopReason apply_action(LoopEvent event, ThinkBudgetController& budget,
                                      Penalty&& penalize) {
    switch (event.action) {
    case LoopAction::SoftPenalty:
        std::forward<Penalty>(penalize)(event);
        break;
    case LoopAction::ForceExitThinking:
        budget.finish_reasoning();
        break;
    case LoopAction::StopWithReason:
        return event.reason;
    case LoopAction::None:
        break;
    }
    return LoopReason::None;
}

} // namespace think_loop
