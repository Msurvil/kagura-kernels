#pragma once

#include "chat_norm/render.hpp"

namespace chat_norm {

enum class Strategy { KeepSystemAndRecent, SlidingSummaryWindow };

struct Budget {
    std::size_t max_prompt_tokens;
    Strategy strategy{Strategy::KeepSystemAndRecent};
    std::size_t max_summary_tokens{192};
};

class BudgetTruncator {
public:
    // The input prompt and its backing storage must outlive the result.
    [[nodiscard]] Prompt truncate(const Prompt& input, Budget budget) &;

private:
    std::string text_;
    std::string summary_;
    std::vector<RenderedMessage> messages_;
};

} // namespace chat_norm
