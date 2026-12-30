#include "reward_core/reward_core.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;
constexpr unsigned items = 120000;
constexpr unsigned rounds = 5;

struct MathCase {
    std::string_view left;
    std::string_view right;
    bool expected;
};
constexpr MathCase math_cases[] = {
    {"2*(x+1)", "2x+2", true},
    {"(x-3)^2", "x^2-6x+9", true},
    {"(x+1)(x-1)", "x^2+1", false},
    {"\\frac{x^2-1}{x-1}", "x+1", true},
    {"\\boxed{\\frac{7}{21}}", "1/3", true},
    {"0.00025", "2.5e-4", true},
    {"\\sqrt{2}^2", "2", true},
    {"\\pi", "22/7", false}
};
struct CodeCase {
    std::string_view text;
    double expected;
};
constexpr CodeCase code_cases[] = {
    {"TAP version 13\n1..4\nok 1\nok 2\nnot ok 3\nok 4", 0.63},
    {"1..2\nok 1 # skip later\nok 2", 0.38},
    {"100% tests passed, 0 tests failed out of 10", 0.88},
    {"0% tests passed, 4 tests failed out of 4", 0.00},
    {"<testsuite tests='10' failures='2' errors='1' skipped='1'/>", 0.48},
    {"<testsuites><testsuite tests='2'/><testsuite tests='3' failures='1'/></testsuites>", 0.68}
};

bool math_item(unsigned i) {
    const auto& item = math_cases[i % std::size(math_cases)];
    const auto result = reward_core::compare(item.left, item.right, i + 1);
    return result.error == reward_core::MathError::none && result.equivalent == item.expected;
}

bool code_item(unsigned i) {
    const auto& item = code_cases[i % std::size(code_cases)];
    const auto result = reward_core::grade_code(item.text, {150, 1, 1}, {100});
    return result && std::abs(result.reward - item.expected) < 1e-13;
}

template<class Verify>
void measure(const char* label, Verify verify) {
    std::array<double, rounds> elapsed{};
    for (auto& seconds : elapsed) {
        unsigned correct = 0;
        const auto start = Clock::now();
        for (unsigned i = 0; i < items; ++i) correct += verify(i);
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (correct != items || seconds <= 0) {
            std::fprintf(stderr, "%s verified %u/%u\n", label, correct, items);
            std::exit(EXIT_FAILURE);
        }
    }
    std::sort(elapsed.begin(), elapsed.end());
    const double median = elapsed[rounds / 2];
    std::printf("%s  %u/%u correct per round  %.0f verifications/sec  %.1f ns/item\n",
                label, items, items, items / median, 1e9 * median / items);
}
} // namespace

int main() {
    std::printf("Median of %u rounds, single thread\n", rounds);
    measure("math", math_item);
    measure("code", code_item);
}
