#pragma once

#include "warm_seeder/histogram.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::cerr << file << '(' << line << ") failed: " << expression << '\n';
    std::exit(EXIT_FAILURE);
}

inline bool near(double actual, double expected, double tolerance = 1e-12) {
    return std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected));
}

template<class Exception = std::invalid_argument, class Function>
bool throws(Function function) {
    try {
        function();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)

namespace test {

inline void add(warm_seeder::Histogram& histogram, std::size_t layer, std::size_t pos,
                warm_seeder::ExpertId id, float gate = 1.0f) {
    CHECK(histogram.add(layer, {pos, {&id, 1}, {&gate, 1}}));
}

} // namespace test
