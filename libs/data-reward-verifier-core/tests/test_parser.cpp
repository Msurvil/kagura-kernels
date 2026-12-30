#include "check.hpp"

#include <numbers>

int main() {
    CHECK(tests::exact("  +2 - 3 * 4 + (8/ 2) \t", {-6}));
    CHECK(tests::exact("2^3^2", {512}));
    CHECK(tests::exact("-2^2", {-4}));
    CHECK(tests::exact("(-2)^2", {4}));
    CHECK(tests::exact("2^-2^2", {1, 16}));
    CHECK(tests::exact("2 -- 3 + +4", {9}));
    CHECK(tests::exact("1e-2(1 + 2)(4 + 1)", {3, 20}));
    CHECK(tests::exact("\\boxed{\\frac{1+2}{\\sqrt{16}}}", {3, 4}));
    CHECK(tests::exact("\\sqrt{\\frac{49}{81}}", {7, 9}));
    CHECK(tests::exact("\\dfrac{-1}{2} + \\tfrac{3}{8}", {-1, 8}));
    CHECK(tests::exact("2\\cdot 3 \\times 5 \\div 4", {15, 2}));
    CHECK(tests::exact("\\left( 1 + \\frac{3}{2} \\right)^{-2}", {4, 25}));
    CHECK(tests::exact("(-3)^{2} + 4^{1/2}", {11}));
    CHECK(tests::exact("sqrt(16/25) + \\sqrt{0}", {4, 5}));
    const auto pi = reward_core::evaluate("2\\pi");
    CHECK(pi && !pi.exact && tests::close(pi.value, 2 * std::numbers::pi));
    const auto root = reward_core::evaluate("\\sqrt{2}");
    CHECK(root && !root.exact && tests::close(root.value, std::numbers::sqrt2));
    const auto power = reward_core::evaluate("27^(1/3)");
    CHECK(power && tests::close(power.value, 3));
    CHECK(reward_core::evaluate("(-pi/pi)^9223372036854775807").value == -1.0);
    const auto variable = reward_core::evaluate("3t^2 - 2t + 1", -3);
    CHECK(variable && variable.exact && variable.fraction == reward_core::Rational{34});
    CHECK(reward_core::evaluate("x").error == reward_core::MathError::unbound_variable);
    CHECK(reward_core::evaluate("x+y", 2).error == reward_core::MathError::multiple_variables);
}
