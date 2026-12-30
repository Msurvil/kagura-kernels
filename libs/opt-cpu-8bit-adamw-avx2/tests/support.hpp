#pragma once

#include "opt8bit/reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace test {

inline void check(bool passed, const char* expression, const char* file, int line) {
    if (!passed) {
        std::fprintf(stderr, "%s(%d) failed: %s\n", file, line, expression);
        std::abort();
    }
}

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

inline constexpr std::array algorithms{opt8bit::Algorithm::adamw, opt8bit::Algorithm::lion};

template<class Exception = std::invalid_argument, class F>
void rejects(F operation) {
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

template<class Array>
bool identical(const Array& a, const Array& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

inline void compare_state(const opt8bit::Optimizer& a, const opt8bit::Optimizer& b) {
    CHECK(a.steps() == b.steps());
    CHECK(test::identical(a.momentum().codes, b.momentum().codes));
    CHECK(test::identical(a.momentum().scales, b.momentum().scales));
    CHECK(test::identical(a.variance().codes, b.variance().codes));
    CHECK(test::identical(a.variance().scales, b.variance().scales));
}

inline void fill(std::span<float> data, std::uint32_t state) {
    for (auto& x : data) {
        state = state * 1664525u + 1013904223u;
        x = static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
    }
}

} // namespace test
