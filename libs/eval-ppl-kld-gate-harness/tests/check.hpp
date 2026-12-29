#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <source_location>
#include <stdexcept>

namespace test {

inline void require(bool condition, std::source_location loc = std::source_location::current()) {
    if (!condition) {
        std::cerr << loc.file_name() << '(' << loc.line() << ") check failed\n";
        std::exit(1);
    }
}

inline void near(double value, double expected, double tolerance = 1e-12,
                 std::source_location loc = std::source_location::current()) {
    if (!(std::abs(value - expected) <= tolerance)) {
        std::cerr.precision(17);
        std::cerr << "Got " << value << ", expected " << expected << " within " << tolerance << '\n';
        test::require(false, loc);
    }
}

template<class Exception, class F>
void throws(F function, std::source_location loc = std::source_location::current()) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    test::require(false, loc);
}

}  // namespace test
