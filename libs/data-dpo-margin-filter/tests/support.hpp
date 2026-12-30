#pragma once

#include <dpo/dpo.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed [%s]\n", file, line, expression);
    std::exit(EXIT_FAILURE);
}

inline bool near(double actual, double expected, double tolerance = 1e-12) {
    return std::abs(actual - expected) <= tolerance;
}

template<class Exception, class F>
bool throws(F action) {
    try {
        action();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

// At beta = 1 the log probabilities yield exactly the requested margin.
constexpr dpo::PreferencePair row(std::uint64_t id, double margin = 1.0,
                                  std::uint32_t chosen = 12, std::uint32_t rejected = 10,
                                  double score = 1.0) {
    return {id, chosen, rejected, score, 0.0, std::min(margin, 0.0),
            std::min(-margin, 0.0), 0.0, 0.0};
}

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
