#pragma once

#include <fpverify/harness.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    std::string(__FILE__) + " line " + std::to_string(__LINE__) + " failed " #condition); } while (false)

namespace test {

using namespace fpverify;

inline void near(double actual, double expected, double tolerance = 1e-12) {
    if (!(std::abs(actual - expected) < tolerance))
        throw std::runtime_error("expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}

template<class F>
void rejects(F f) {
    try {
        f();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

void ties_flip();
void dump_roundtrip(Precision precision);
void dump_errors();
void json();
void fixture();

} // namespace test
