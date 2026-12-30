#include "think_loop/think_budget.hpp"

namespace think_loop {

ThinkBudgetController::ThinkBudgetController(std::uint64_t total_tokens, BudgetConfig config,
                                             std::span<const TokenId> closing_tokens)
    : config_(config), closing_(closing_tokens.begin(), closing_tokens.end()) {
    if (config_.min_answer_reserve == 0) {
        config_.min_answer_reserve = 1;
    }
    reset(total_tokens);
}

void ThinkBudgetController::reset(std::uint64_t total_tokens) noexcept {
    remaining_ = total_tokens;
    thought_ = 0;
    cursor_ = 0;
    phase_ = Phase::Reasoning;
    reason_ = CloseReason::None;

    // A prompt too short for both parts must start directly in answer mode.
    if (remaining_ < config_.min_answer_reserve ||
        remaining_ - config_.min_answer_reserve < closing_.size()) {
        phase_ = Phase::Answering;
        reason_ = CloseReason::AnswerReserve;
        return;
    }
    check_limits();
}

void ThinkBudgetController::check_limits() noexcept {
    if (remaining_ - config_.min_answer_reserve <= closing_.size()) {
        close(CloseReason::AnswerReserve);
    } else if (thought_ >= config_.max_think_tokens) {
        close(CloseReason::ThinkLimit);
    }
}

void ThinkBudgetController::close(CloseReason reason) noexcept {
    reason_ = reason;
    phase_ = closing_.empty() ? Phase::Answering : Phase::ClosingThink;
}

void ThinkBudgetController::finish_reasoning() noexcept {
    if (phase_ == Phase::Reasoning) {
        close(CloseReason::Requested);
    }
}

} // namespace think_loop
