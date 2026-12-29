#include "grpo/reward.hpp"

#include <algorithm>
#include <stdexcept>

namespace grpo {

double RewardBreakdown::value() const noexcept {
    return std::clamp(-1.0 + compilation + warnings + tests + sanitizer + runtime - penalty,
                      -1.0, 1.0);
}

RewardBreakdown CodeRewardEvaluator::evaluate(const Evaluation& input) const {
    if (input.passed > input.total || input.runtime.count() < 0 || input.runtime_budget.count() < 0) {
        throw std::invalid_argument("invalid test counts or runtime");
    }
    if (!input.compiled) {
        return {};
    }

    RewardBreakdown result;
    result.compilation = 0.25;
    result.warnings = input.warning_free ? 0.125 : 0.0;
    if (input.total != 0) {
        result.tests = 1.25 * (static_cast<double>(input.passed) / input.total);
    }
    result.sanitizer = input.sanitizer_clean ? 0.25 : 0.0;
    if (!input.timed_out && input.runtime_budget.count() > 0 && input.runtime <= input.runtime_budget) {
        result.runtime = 0.125;
    }
    result.penalty = input.formatted ? 0.0 : 0.125;
    if (input.byte_budget != 0 && input.source_bytes > input.byte_budget) {
        const double excess = static_cast<double>(input.source_bytes - input.byte_budget);
        result.penalty += 0.125 * std::min(excess / input.byte_budget, 1.0);
    }
    return result;
}

} // namespace grpo
