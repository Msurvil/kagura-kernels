#pragma once

#include <glp/solver.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>

using A = glp::Allowed;
using L = glp::Layout;
using O = glp::Objective;

namespace test {

inline void check(bool passed, const char* expression, const char* file, int line) {
    if (!passed) {
        std::fprintf(stderr, "%s:%d failed: %s\n", file, line, expression);
        std::abort();
    }
}

template<class Exception, class Function>
bool throws(Function action) {
    try {
        action();
    } catch (const Exception&) {
        return true;
    }
    return false;
}

inline glp::Cost score(std::span<const L> layouts, std::span<const glp::Edge> edges) {
    glp::Cost result;
    for (const auto& edge : edges) {
        if (layouts[edge.from] != layouts[edge.to]) {
            ++result.transposes;
            result.bytes += edge.bytes;
        }
    }
    return result;
}

} // namespace test

#define CHECK(...) ::test::check((__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)
