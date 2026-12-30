#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace reward_core {

inline constexpr std::size_t max_report_bytes = 1024 * 1024;

enum class Format { automatic, tap, ctest, junit };
enum class CodeError { none, malformed, inconsistent, limit, no_tests, invalid_constraints };

struct TestSummary {
    std::uint32_t total = 0;
    std::uint32_t failed = 0;
    std::uint32_t skipped = 0;
    constexpr std::uint32_t passed() const noexcept { return total - failed - skipped; }
    friend constexpr bool operator==(TestSummary, TestSummary) = default;
};

struct Report {
    CodeError error = CodeError::none;
    TestSummary tests{};
    constexpr explicit operator bool() const noexcept { return error == CodeError::none; }
};

struct Measurements {
    double runtime_ms = 0.0;
    std::uint32_t warnings = 0;
    std::uint32_t formatting_violations = 0;
};

struct Policy {
    double runtime_budget_ms = 0.0;  // Zero disables the overtime penalty.
    double overtime_penalty = 0.10;  // Maximum deduction, reached at twice the budget.
    double warning_penalty = 0.02;
    double formatting_penalty = 0.05;
};

struct Grade {
    CodeError error = CodeError::none;
    TestSummary tests{};
    Measurements measurements{};
    double reward = 0.0;
    constexpr explicit operator bool() const noexcept { return error == CodeError::none; }
};

[[nodiscard]] Report parse_report(std::string_view text,
                                  Format format = Format::automatic) noexcept;
[[nodiscard]] Grade grade_code(std::string_view text, Measurements measurements = {},
                               Policy policy = {}, Format format = Format::automatic) noexcept;
// Strict preference. Retain the earlier entry when neither grade wins.
[[nodiscard]] bool better(const Grade& candidate, const Grade& incumbent) noexcept;

} // namespace reward_core
