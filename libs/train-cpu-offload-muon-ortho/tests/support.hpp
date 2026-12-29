#pragma once

#include <muon/muon.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <source_location>
#include <span>
#include <vector>

namespace test {

using std::size_t;
using Buffer = std::vector<float>;

inline void check(bool condition, const char* message,
                  std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::cerr << where.file_name() << '(' << where.line() << ") " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

inline Buffer random_buffer(size_t count, std::uint32_t seed) {
    Buffer data(count);
    for (auto& value : data) {
        seed = seed * 1664525u + 1013904223u;
        value = static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
    }
    return data;
}

template<class Container>
double norm(const Container& x) {
    double sum = 0;
    for (double v : x) {
        sum += v * v;
    }
    return std::sqrt(sum);
}

template<class A, class B>
double distance(const A& a, const B& b) {
    check(a.size() == b.size(), "different extents");
    double sum = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double delta = static_cast<double>(a[i]) - b[i];
        sum += delta * delta;
    }
    return std::sqrt(sum);
}

template<class A, class B>
void close(const A& actual, const B& expected, double tolerance,
           std::source_location where = std::source_location::current()) {
    const double error = test::distance(actual, expected) / std::max(test::norm(expected), 1.0e-30);
    if (!(error <= tolerance)) {
        std::cerr << "relative error " << error << " exceeds " << tolerance << '\n';
        check(false, "numerical mismatch", where);
    }
}

inline constexpr muon::Backend backends[]{muon::Backend::scalar, muon::Backend::automatic};

} // namespace test
