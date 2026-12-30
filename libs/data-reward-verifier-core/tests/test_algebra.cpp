#include "check.hpp"

int main() {
    struct Pair {
        std::string_view left;
        std::string_view right;
        bool equivalent;
    };
    constexpr Pair cases[] = {
        {"2*(x+1)", "2x + 2", true},
        {"(x+1)(x-1)", "x^2-1", true},
        {"(x+1)^3", "x^3 + 3x^2 + 3x + 1", true},
        {"(x-2)^4", "x^4 - 8x^3 + 24x^2 - 32x + 16", true},
        {"(x-1)(x+2)(x-3)", "x^3-2x^2-5x+6", true},
        {"x/3 + x/7", "10x/21", true},
        {"2x/3 - x/5", "\\boxed{\\frac{7x}{15}}", true},
        {"2.5e-1 (z+4)", "1+z/4", true},
        {"\\frac{x^2-1}{x-1}", "x+1", true},
        {"(x+1)^-2", "1/(x^2+2x+1)", true},
        {"\\sqrt{x^4}", "x^2", true},
        {"\\sqrt{x}", "x^{1/2}", true},
        {"\\sqrt{x-25}^2", "x-25", true},
        {"sqrt(1-x^2)", "sqrt((1-x)(1+x))", true},
        {"(x-x)/7", "0", true}, {"x/x", "1", true},
        {"\\pi x^2", "x*x*pi", true},
        {"\\sqrt{2}x + \\sqrt{8}x", "3x\\sqrt{2}", true},
        {"\\boxed{\\frac{1}{3}}", "(2+2)/12", true},
        {"\\frac{1}{\\frac{2}{3}}", "1.5", true},
        {"\\sqrt{2}^2", "2", true},
        {"\\frac{2\\pi}{3}", "2.094395102393195", true},
        {"3^2+4^2", "5^2", true},
        {"1.01e2", "101", true},
        {"\\boxed{1/3}", "0.333", false},
        {"\\sqrt{2}", "1.4142", false},
        {"\\pi", "22/7", false}, {"-2^2", "4", false},
        {"x(x+1)", "x^2+1", false},
        {"x^2", "x", false}, {"x^3", "x", false},
        {"\\sqrt{x^2}", "x", false},
        {"sqrt((x-12)^2)", "12-x", false},
        {"sqrt((x+12)^2)", "12+x", false},
        {"(x+1)^2", "x^2+1", false},
        {"x/7 + x/3", "11x/21", false},
        {"1/x", "x", false},
        {"(x-1)x(x+1)(x-2)(x+2)", "0", false},
        {"x + 1/1000000000", "x", false},
        {"x^2+2x-3", "(x+3)(x+1)", false},
    };
    for (const auto& item : cases) {
        const auto result = reward_core::compare(item.left, item.right);
        CHECK_INPUT(item.left, result.error == reward_core::MathError::none);
        CHECK_INPUT(item.left, result.equivalent == item.equivalent);
        CHECK_INPUT(item.left, result.reward() == (item.equivalent ? 1.0 : 0.0));
        const auto reversed = reward_core::compare(item.right, item.left);
        CHECK_INPUT(item.right, reversed.equivalent == result.equivalent);
        CHECK_INPUT(item.right, reversed.samples == result.samples);
    }
    CHECK(reward_core::compare("x", "x").samples == reward_core::required_samples);
    CHECK(reward_core::compare("x", "y").error == reward_core::MathError::multiple_variables);
    CHECK(reward_core::compare("1/(x-x)", "0").error == reward_core::MathError::division_by_zero);
    CHECK(reward_core::compare("sqrt(-x^2-1)", "1").error == reward_core::MathError::domain);
    CHECK(reward_core::compare("sqrt(1-900x^2)", "sqrt(1-900x^2)").error ==
          reward_core::MathError::insufficient_samples);
}
