#pragma once

#include <retention_guard/guard.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rg = retention_guard;

inline void require(bool ok, const char* expression, int line) {
    if (ok) return;
    std::cerr << "line " << line << " failed " << expression << '\n';
    std::exit(EXIT_FAILURE);
}
#define CHECK(expr) require(bool(expr), #expr, __LINE__)

inline void close_to(double value, double expected, double tolerance = 2e-13) {
    if (std::abs(value - expected) <= tolerance * std::max(1.0, std::abs(expected))) return;
    std::cerr.precision(17);
    std::cerr << "expected " << expected << ", got " << value << '\n';
    std::exit(EXIT_FAILURE);
}

template<class Exception = std::invalid_argument, class F>
void rejects(F&& fn) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected an exception");
}

inline rg::Domain binary(std::string name = "code") {
    return {std::move(name), 2, {0, 0}, {0, 1}, {{0, 1}}};
}

inline rg::Domain generated(std::size_t n, std::size_t rows, unsigned state) {
    rg::Domain d{"generated", n, {}, {}, {}};
    auto next = [&] {
        state = 1664525u * state + 1013904223u;
        return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    };
    for (std::size_t i = 0; i < n * rows; ++i) {
        d.base_logits.push_back(8 * next());
        d.direction.push_back(next());
    }
    for (std::size_t i = 0; i < rows; ++i)
        d.labels.push_back({(5 * i + 1) % n, (3 * i + 2) % n});
    return d;
}
