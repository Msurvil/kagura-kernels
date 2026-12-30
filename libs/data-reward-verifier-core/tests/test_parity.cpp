#include "check.hpp"

#include <numeric>
#include <string>

int main() {
    // The independent reference keeps inputs narrow enough to compute
    // unreduced products and sums directly, then normalizes just once.
    std::uint32_t state = 92;
    const auto draw = [&]() -> std::int64_t {
        state = state * 1664525U + 1013904223U;
        return 1 + state % 100000U;
    };
    for (int i = 0; i < 10000; ++i) {
        const auto a = draw() * (i % 2 ? 1 : -1);
        const auto b = draw();
        const auto c = draw() * (i % 4 < 2 ? 1 : -1);
        const auto d = draw();
        const auto left = "(" + std::to_string(a) + "/" + std::to_string(b) + ")";
        const auto right = "(" + std::to_string(c) + "/" + std::to_string(d) + ")";
        const auto verify = [&](char op, std::int64_t num, std::int64_t den) {
            const auto divisor = std::gcd(num, den) * (den < 0 ? -1 : 1);
            const auto text = left + op + right;
            CHECK_INPUT(text, tests::exact(text, {num / divisor, den / divisor}));
        };
        verify('+', a * d + b * c, b * d);
        verify('-', a * d - b * c, b * d);
        verify('*', a * c, b * d);
        verify('/', a * d, b * c);
    }
    for (int x = -50; x <= 50; ++x) {
        const auto polynomial = reward_core::evaluate("(x-3)(x+1)(2x-1)", x);
        const auto expected = 2*x*x*x - 5*x*x - 4*x + 3;
        CHECK(polynomial && polynomial.exact && polynomial.fraction == reward_core::Rational{expected});
        const auto radical = reward_core::evaluate("sqrt(x^2+2)/3", x);
        CHECK(radical && tests::close(radical.value, std::sqrt(x*x + 2.0) / 3));
    }
    for (int total = 1; total <= 50; ++total) {
        for (int failed = 0; failed <= total; ++failed) {
            const int percent = (100 * (total - failed) + total / 2) / total;
            const auto ctest = std::to_string(percent) + "% tests passed, " +
                std::to_string(failed) + " tests failed out of " + std::to_string(total);
            const auto xml = "<testsuite tests='" + std::to_string(total) +
                "' failures='" + std::to_string(failed) + "'/>";
            std::string tap = "1.." + std::to_string(total) + "\n";
            for (int i = 0; i < total; ++i) tap += i < failed ? "not ok\n" : "ok\n";
            for (const auto& text : {ctest, xml, tap}) {
                const auto grade = reward_core::grade_code(text);
                CHECK_INPUT(text, grade && tests::close(grade.reward, 1.0 - double(failed) / total));
            }
        }
    }
}
