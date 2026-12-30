#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace reward_core {

inline constexpr std::size_t max_expression_bytes = 4096;
inline constexpr std::size_t max_instructions = 256;
inline constexpr unsigned max_depth = 48;
inline constexpr unsigned required_samples = 12;
inline constexpr std::uint64_t default_seed = 0x6a09e667f3bcc909ULL;

enum class MathError {
    none, syntax, limit, overflow, division_by_zero, domain, unbound_variable,
    multiple_variables, insufficient_samples
};

// A successful exact result has a positive denominator and coprime terms.
struct Rational {
    std::int64_t numerator = 0;
    std::int64_t denominator = 1;
    friend constexpr bool operator==(Rational, Rational) = default;
};

struct Evaluation {
    MathError error = MathError::none;
    bool exact = false;
    Rational fraction{};  // Meaningful only for exact results.
    double value = 0.0;
    constexpr explicit operator bool() const noexcept { return error == MathError::none; }
};

struct Comparison {
    MathError error = MathError::none;
    bool equivalent = false;
    unsigned samples = 0;  // Defined variable assignments compared.
    constexpr double reward() const noexcept {
        return error == MathError::none && equivalent ? 1.0 : 0.0;
    }
};

[[nodiscard]] Evaluation evaluate(std::string_view expression) noexcept;
[[nodiscard]] Evaluation evaluate(std::string_view expression, std::int64_t variable) noexcept;
[[nodiscard]] Comparison compare(std::string_view left, std::string_view right,
                                 std::uint64_t seed = default_seed) noexcept;

} // namespace reward_core
