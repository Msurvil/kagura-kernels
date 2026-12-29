#pragma once

#include <chrono>
#include <cstdint>

namespace grpo {

// A zero budget disables its corresponding bonus or penalty.
struct Evaluation {
    bool compiled = false;
    bool warning_free = false;
    std::uint32_t passed = 0;
    std::uint32_t total = 0;
    bool sanitizer_clean = false;
    std::chrono::nanoseconds runtime{};
    std::chrono::nanoseconds runtime_budget{};
    bool timed_out = false;
    bool formatted = true;
    std::uint32_t source_bytes = 0;
    std::uint32_t byte_budget = 0;
};

struct RewardBreakdown {
    double compilation = 0;
    double warnings = 0;
    double tests = 0;
    double sanitizer = 0;
    double runtime = 0;
    double penalty = 0;

    [[nodiscard]] double value() const noexcept;
};

class CodeRewardEvaluator {
public:
    // Throws std::invalid_argument for inconsistent counts or negative times.
    [[nodiscard]] RewardBreakdown evaluate(const Evaluation& input) const;
};

} // namespace grpo
