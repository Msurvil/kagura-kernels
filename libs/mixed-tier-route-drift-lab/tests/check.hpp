#pragma once

#include "route_drift/routing.hpp"

#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <source_location>
#include <stdexcept>

namespace test {

inline void check(bool condition, std::source_location at = std::source_location::current()) {
    if (!condition) {
        std::cerr << at.file_name() << '(' << at.line() << ") check failed\n";
        std::exit(EXIT_FAILURE);
    }
}

inline void near(double actual, double expected, double tolerance = 1e-12,
                 std::source_location at = std::source_location::current()) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << at.file_name() << '(' << at.line() << ") expected " << expected
                  << ", got " << actual << '\n';
        std::exit(EXIT_FAILURE);
    }
}

template<class Error = std::invalid_argument, class Function>
void rejects(Function run, std::source_location at = std::source_location::current()) {
    try {
        run();
    } catch (const Error&) {
        return;
    }
    check(false, at);
}

inline route_drift::Route route(std::initializer_list<route_drift::Expert> ids,
                                std::initializer_list<double> weights, double margin = 0.0) {
    return {ids, weights, margin};
}

} // namespace test
