#pragma once

#include "../support/synthetic.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace test {
using namespace example;
inline constexpr Loss all_losses[] = {Loss::ForwardKL, Loss::ReverseKL, Loss::JSD};

inline void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

inline void near(double actual, double expected, double atol = 1e-12, double rtol = 0) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > atol + rtol * std::abs(expected)) {
        std::cerr.precision(17);
        std::cerr << "Got " << actual << ", expected " << expected << '\n';
        throw std::runtime_error("value mismatch");
    }
}

inline void compare(const Vector& actual, const Vector& expected,
                    double atol = 1e-12, double rtol = 0) {
    check(actual.size() == expected.size(), "vector size mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i)
        near(actual[i], expected[i], atol, rtol);
}

template<class Run>
void convergence(Run& run, Loss loss) {
    const auto opt = schedule();
    const double initial = run.evaluate(loss);
    check(initial > 0.01, "initial condition too easy");
    double last = initial;
    for (int i = 1; i <= training_steps; ++i) {
        run.step(loss, opt, i);
        const double value = run.evaluate(loss);
        if (i == 1 || i % 10 == 0 || value > last)
            std::cout << "step " << i << " mean loss " << value << " previous " << last << '\n';
        check(std::isfinite(value) && value >= 0 && value <= last, "loss increased");
        last = value;
    }
    check(last < 1e-3, "convergence threshold");
}
} // namespace test
