#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <source_location>

namespace test {

inline void require(bool passed, std::source_location at = std::source_location::current()) {
    if (!passed) {
        std::cerr << at.file_name() << '(' << at.line() << ") check failed\n";
        std::exit(EXIT_FAILURE);
    }
}

inline void near(double actual, double expected, double tolerance = 1e-12,
                 std::source_location at = std::source_location::current()) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr.precision(17);
        std::cerr << at.file_name() << '(' << at.line() << ") got " << actual
                  << ", expected " << expected << " within " << tolerance << '\n';
        std::exit(EXIT_FAILURE);
    }
}

template<class Exception, class Action>
void throws(Action action, std::source_location at = std::source_location::current()) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    test::require(false, at);
}

} // namespace test
