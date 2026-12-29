#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <source_location>

namespace test {

inline void check(bool condition, std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::cerr << where.file_name() << '(' << where.line() << ") check failed\n";
        std::exit(EXIT_FAILURE);
    }
}

inline void near(double actual, double expected, double tolerance,
                 std::source_location where = std::source_location::current()) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << "Expected " << expected << " within " << tolerance << ", got " << actual << '\n';
        test::check(false, where);
    }
}

template<class Exception, class Action>
void throws(Action action, std::source_location where = std::source_location::current()) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    test::check(false, where);
}

} // namespace test
