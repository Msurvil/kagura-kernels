#pragma once

#include "draft_markov/booster.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace dm = draft_markov;

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* condition) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, condition);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) test::fail(__FILE__, __LINE__, #expr); } while (false)

inline void near(double actual, double expected, double tolerance) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::fprintf(stderr, "actual %.17g expected %.17g tolerance %.4g\n",
                     actual, expected, tolerance);
        std::abort();
    }
}

inline void feed(dm::TransitionCounter& counter, std::initializer_list<dm::Token> stream) {
    counter.reset_context();
    for (dm::Token token : stream) {
        CHECK(counter.accept(token));
    }
}

inline void normalized(std::span<const float> probabilities) {
    double sum = 0.0;
    for (float p : probabilities) {
        CHECK(p >= 0.0f && p <= 1.0f);
        sum += p;
    }
    test::near(sum, 1.0, 1.3e-7);
}

inline std::vector<double> reference(std::span<const float> input, const dm::SparseBias& bias,
                                     double beta, std::span<const dm::Token> ids = {}) {
    std::vector<double> scores;
    const double base = *std::max_element(input.begin(), input.end());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto token = ids.empty() ? static_cast<dm::Token>(i) : ids[i];
        scores.push_back((input[i] - base) + beta * bias.log_probability(token));
    }
    const double maximum = *std::max_element(scores.begin(), scores.end());
    double sum = 0.0;
    for (double& value : scores) {
        value = std::exp(value - maximum);
        sum += value;
    }
    for (double& value : scores) {
        value /= sum;
    }
    return scores;
}

} // namespace test
