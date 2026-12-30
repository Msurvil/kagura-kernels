#pragma once

#include "think_loop/token.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace think_loop {

enum class Phase { Reasoning, ClosingThink, Answering };
enum class CloseReason { None, ThinkLimit, AnswerReserve, Requested };

struct BudgetConfig {
    std::uint64_t max_think_tokens = (std::numeric_limits<std::uint64_t>::max)();
    std::uint64_t min_answer_reserve = 1; // A nonempty budget always keeps at least one.
};

class ThinkBudgetController {
public:
    ThinkBudgetController(std::uint64_t total_tokens, BudgetConfig config,
                          std::span<const TokenId> closing_tokens);

    void reset(std::uint64_t total_tokens) noexcept;
    void finish_reasoning() noexcept;

    [[nodiscard]] Phase phase() const noexcept { return phase_; }
    [[nodiscard]] CloseReason close_reason() const noexcept { return reason_; }
    [[nodiscard]] std::uint64_t remaining_tokens() const noexcept { return remaining_; }
    [[nodiscard]] std::uint64_t think_tokens() const noexcept { return thought_; }

    // The sampler sees the phase of the token being produced. Forced tokens bypass it.
    template<class Sampler>
    [[nodiscard]] std::optional<TokenId> next(Sampler&& sample) {
        if (remaining_ == 0) {
            return std::nullopt;
        }
        if (phase_ == Phase::ClosingThink) {
            const auto token = closing_[cursor_++];
            --remaining_;
            if (cursor_ == closing_.size()) {
                phase_ = Phase::Answering;
            }
            return token;
        }
        const TokenId token = std::forward<Sampler>(sample)(phase_);
        --remaining_;
        if (phase_ == Phase::Reasoning) {
            ++thought_;
            check_limits();
        }
        return token;
    }

private:
    void check_limits() noexcept;
    void close(CloseReason reason) noexcept;

    BudgetConfig config_;
    std::vector<TokenId> closing_;
    std::uint64_t remaining_{};
    std::uint64_t thought_{};
    std::size_t cursor_{};
    Phase phase_{};
    CloseReason reason_{};
};

} // namespace think_loop
