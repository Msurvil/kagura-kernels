#include "reward_core/code.hpp"

#include <algorithm>
#include <cmath>

namespace reward_core {
namespace {
bool weight(double x) noexcept {
    return std::isfinite(x) && x >= 0 && x <= 1;
}
} // namespace

Grade grade_code(std::string_view text, Measurements measurements, Policy policy,
                 Format format) noexcept {
    const double runtime = measurements.runtime_ms;
    const double budget = policy.runtime_budget_ms;
    if (!std::isfinite(runtime) || runtime < 0 || !std::isfinite(budget) || budget < 0 ||
        !weight(policy.overtime_penalty) || !weight(policy.warning_penalty) ||
        !weight(policy.formatting_penalty)) return {CodeError::invalid_constraints};

    const auto report = parse_report(text, format);
    if (!report) return {report.error};

    double overtime = 0;
    if (budget > 0 && runtime > budget) {
        const double excess = runtime - budget;
        overtime = excess >= budget ? 1.0 : excess / budget;
    }
    const double fraction = static_cast<double>(report.tests.passed()) / report.tests.total;
    const double deductions = overtime * policy.overtime_penalty +
        measurements.warnings * policy.warning_penalty +
        measurements.formatting_violations * policy.formatting_penalty;
    return {CodeError::none, report.tests, measurements, std::clamp(fraction - deductions, 0.0, 1.0)};
}

bool better(const Grade& a, const Grade& b) noexcept {
    if (a.error != CodeError::none || b.error != CodeError::none)
        return a.error == CodeError::none;
    if (a.reward != b.reward) return a.reward > b.reward;
    const auto first = static_cast<std::uint64_t>(a.tests.passed()) * b.tests.total;
    const auto second = static_cast<std::uint64_t>(b.tests.passed()) * a.tests.total;
    if (first != second) return first > second;
    if (a.tests.passed() != b.tests.passed()) return a.tests.passed() > b.tests.passed();
    if (a.tests.failed != b.tests.failed) return a.tests.failed < b.tests.failed;
    if (a.tests.skipped != b.tests.skipped) return a.tests.skipped < b.tests.skipped;
    const auto& x = a.measurements;
    const auto& y = b.measurements;
    if (x.formatting_violations != y.formatting_violations)
        return x.formatting_violations < y.formatting_violations;
    if (x.warnings != y.warnings) return x.warnings < y.warnings;
    return x.runtime_ms < y.runtime_ms;
}
} // namespace reward_core
