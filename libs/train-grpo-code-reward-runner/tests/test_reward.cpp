#include "grpo/reward.hpp"
#include "test.hpp"

#include <limits>

using namespace std::chrono_literals;

int main() {
    const grpo::CodeRewardEvaluator evaluator;
    grpo::Evaluation input;
    const auto score = [&] { return evaluator.evaluate(input).value(); };
    CHECK(score() == -1.0);
    input.compiled = true;
    CHECK(score() == -0.75);
    input.warning_free = true;
    CHECK(score() == -0.625);
    input.passed = 1;
    input.total = 3;
    CHECK(test::near(evaluator.evaluate(input).tests, 1.25 / 3));
    input.passed = 3;
    CHECK(score() == 0.625);
    input.sanitizer_clean = true;
    CHECK(score() == 0.875);
    input.runtime_budget = 50ms;
    input.runtime = 50ms;
    CHECK(score() == 1.0);
    input.runtime += 1ns;
    CHECK(score() == 0.875);
    input.runtime = 1ns;
    input.timed_out = true;
    CHECK(score() == 0.875);
    input.timed_out = false;

    input.source_bytes = 100;
    CHECK(score() == 1.0);
    input.byte_budget = 100;
    CHECK(score() == 1.0);
    input.source_bytes = 150;
    CHECK(evaluator.evaluate(input).penalty == 0.0625);
    input.formatted = false;
    CHECK(score() == 0.8125);
    input.source_bytes = std::numeric_limits<std::uint32_t>::max();
    CHECK(score() == 0.75);
    input.compiled = false;
    CHECK(score() == -1.0);
    CHECK(evaluator.evaluate(input).tests == 0.0);

    input.compiled = true;
    input.passed = input.total = std::numeric_limits<std::uint32_t>::max();
    CHECK(score() == 0.75);
    for (std::uint32_t n = 0; n <= 100; ++n) {
        input.total = n;
        double previous = -1.0;
        for (std::uint32_t p = 0; p <= n; ++p) {
            input.passed = p;
            const double value = score();
            CHECK(value >= previous && value <= 1.0);
            const double fraction = n == 0 ? 0.0 : static_cast<double>(p) / n;
            CHECK(test::near(value, -0.5 + 1.25 * fraction));
            previous = value;
        }
    }
    input.passed = 101;
    CHECK(test::invalid(score));
    input.total = 0;
    CHECK(test::invalid(score));
    input.passed = 0;
    input.runtime = -1ns;
    CHECK(test::invalid(score));
    input.runtime = 0ns;
    input.runtime_budget = -1ns;
    CHECK(test::invalid(score));
}
