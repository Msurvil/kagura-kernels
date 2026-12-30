#pragma once

#include "reward_core/math.hpp"

namespace reward_core::detail {

[[nodiscard]] Evaluation exact(Rational fraction) noexcept;
[[nodiscard]] Evaluation decimal(std::string_view mantissa, int exponent, bool negative) noexcept;
[[nodiscard]] Evaluation negate(Rational r) noexcept;
[[nodiscard]] Evaluation add(Rational a, Rational b, bool subtract) noexcept;
[[nodiscard]] Evaluation multiply(Rational a, Rational b, bool divide) noexcept;
[[nodiscard]] Evaluation power(Rational base, std::int64_t exponent) noexcept;
[[nodiscard]] Evaluation root(Rational r) noexcept;

} // namespace reward_core::detail
