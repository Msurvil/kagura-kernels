#include "check.hpp"

#include <array>
#include <bit>
#include <string>

int main() {
    for (std::uint64_t seed = 0; seed < 512; ++seed) {
        const auto match = reward_core::compare("(x+1)^3", "x^3+3x^2+3x+1", seed);
        CHECK(match.equivalent && match.samples == reward_core::required_samples);
        const auto mismatch = reward_core::compare("sqrt(x^2)", "x", seed);
        const auto repeat = reward_core::compare("sqrt(x^2)", "x", seed);
        CHECK(!mismatch.equivalent && mismatch.error == reward_core::MathError::none);
        CHECK(mismatch.samples == repeat.samples && mismatch.samples == 2);
        CHECK(reward_core::compare("1/(x-1)", "(x+1)/(x^2-1)", seed).equivalent);
        CHECK(reward_core::compare("sqrt(1-x^2)", "sqrt(1-x*x)", seed).equivalent);
    }

    constexpr auto tap = "1..4\nok 1\nnot ok 2\nok 3\nok 4";
    constexpr auto xml = "<testsuite tests='4' failures='1'/>";
    constexpr auto ctest = "75% tests passed, 1 tests failed out of 4";
    constexpr reward_core::Measurements measurements{127.25, 3, 1};
    constexpr reward_core::Policy policy{100.0};
    const auto expected = reward_core::grade_code(tap, measurements, policy);
    CHECK(expected);
    for (int i = 0; i < 2000; ++i) {
        for (const auto* text : {tap, xml, ctest}) {
            const auto grade = reward_core::grade_code(text, measurements, policy);
            CHECK(grade && grade.tests == expected.tests);
            CHECK(std::bit_cast<std::uint64_t>(grade.reward) == std::bit_cast<std::uint64_t>(expected.reward));
            CHECK(!reward_core::better(grade, expected) && !reward_core::better(expected, grade));
        }
    }
    const std::array candidates{
        reward_core::grade_code("bad"), reward_core::grade_code("not ok"),
        reward_core::grade_code("ok", {1, 500}), expected,
        reward_core::grade_code(xml), reward_core::grade_code(tap),
        reward_core::grade_code("ok", {2}), reward_core::grade_code("ok", {1})
    };
    for (const auto& a : candidates) {
        for (const auto& b : candidates) {
            if (!reward_core::better(a, b)) continue;
            CHECK(!reward_core::better(b, a));
            for (const auto& c : candidates)
                if (reward_core::better(b, c)) CHECK(reward_core::better(a, c));
        }
    }

    // Exercise truncated, mutated and arbitrary bytes with a repeatable corpus.
    std::uint32_t state = 98765;
    const auto next = [&] {
        state = state * 1664525U + 1013904223U;
        return state >> 16;
    };
    for (unsigned i = 0; i < 12000; ++i) {
        std::string text = i % 2 ? "<testsuite tests='12' failures='1'/>" : "\\frac{1+x}{x^2-3}";
        if (i % 3 == 0) text = "1..2\nok 1\nnot ok 2";
        const auto changes = 1 + next() % 10;
        for (unsigned j = 0; j < changes; ++j)
            text[next() % text.size()] = static_cast<char>(next() & 127U);
        text.resize(next() % (text.size() + 1));
        const auto grade = reward_core::grade_code(text);
        CHECK(grade.reward >= 0 && grade.reward <= 1);
        if (grade) CHECK(grade.tests.passed() <= grade.tests.total && grade.tests.total > 0);
        const auto result = reward_core::evaluate(text, 3);
        if (result) CHECK(std::isfinite(result.value));
    }
}
