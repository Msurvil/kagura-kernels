#include "check.hpp"

#include <string>

int main() {
    using reward_core::MathError;
    constexpr std::string_view invalid[] = {
        "", " ", "()", "(1", "1)", "(1}", "[1]", "1+*", "2//3", "3**2", "4^^2",
        "1 2", "1..2", "2.0.3", ".", ".e3", "1e", "1e-", "1E++3", "--", "++",
        "+/3", "2@", "x2", "xx", "NaN", "nan", "Inf", "-Infinity", "sin(1)",
        "\\", "\\unknown{1}", "\\frac12", "\\frac{1}", "\\frac{1}{}", "\\frac{1}(2)",
        "\\sqrt", "\\sqrt{}", "\\boxed{2", "\\left(3)", "(3\\right)", "\\pii", "{}",
        std::string_view("1\0+2", 4)
    };
    for (auto text : invalid) {
        CHECK_INPUT(text, !reward_core::evaluate(text, 1));
        const auto result = reward_core::compare(text, text);
        CHECK_INPUT(text, !result.equivalent && result.reward() == 0.0);
    }
    constexpr std::string_view overflow[] = {
        "9223372036854775808", "-9223372036854775809", "9223372036854775807+1",
        "-9223372036854775808-1", "-(-9223372036854775808)", "-9223372036854775808/-1",
        "1/-9223372036854775808", "9223372036854775807*2", "3037000500^2",
        "9223372036854775807/2+9223372036854775807/3", "1/3037000500/3037000500",
        "1/9223372036854775807 + 1/9223372036854775806", "2^63", "2^-63",
        "2^9223372036854775807", "1e19", "1e-19", "1e9999999999999", "1e-9999999999",
        "108420217248550443400745280086994171142578125e-63", "pi^1000", "pi^-1000",
        "(pi^610)*(pi^610)", "(pi^-610)/(pi^610)"
    };
    for (auto text : overflow)
        CHECK_INPUT(text, reward_core::evaluate(text).error == MathError::overflow);
    for (const auto* text : {"1/0", "0/0", "1/(3-3)", "0^-2", "\\frac{1}{0}", "pi/(pi-pi)"})
        CHECK_INPUT(text, reward_core::evaluate(text).error == MathError::division_by_zero);
    for (const auto* text : {"0^0", "(-1)^0.5", "\\sqrt{-1}", "sqrt(-pi)", "(-2)^pi"})
        CHECK_INPUT(text, reward_core::evaluate(text).error == MathError::domain);

    std::string nested(reward_core::max_depth, '(');
    nested += '1';
    nested.append(reward_core::max_depth, ')');
    CHECK(tests::exact(nested, {1}));
    CHECK(reward_core::evaluate("(" + nested + ")").error == MathError::limit);
    CHECK(reward_core::evaluate(std::string(2000, '-') + "1").error == MathError::limit);
    std::string powers = "1";
    for (unsigned i = 0; i <= reward_core::max_depth; ++i) powers += "^1";
    CHECK(reward_core::evaluate(powers).error == MathError::limit);
    std::string sum = "1";
    for (unsigned i = 1; i < reward_core::max_instructions / 2; ++i) sum += "+1";
    CHECK(tests::exact(sum, {128}));
    CHECK(reward_core::evaluate(sum + "+1").error == MathError::limit);
    std::string padded(reward_core::max_expression_bytes - 1, ' ');
    padded += '1';
    CHECK(tests::exact(padded, {1}));
    CHECK(reward_core::evaluate(padded + " ").error == MathError::limit);
    CHECK(reward_core::evaluate(std::string(100000, '(')).error == MathError::limit);
}
