#pragma once

#include "graph_ssa/graph.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ir = graph_ssa;

namespace test {

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s:%d failed %s\n", file, line, expression);
        std::abort();
    }
}

template<class Error, class F>
bool throws(F&& run) {
    try {
        run();
    } catch (const Error&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
#define THROWS(error, ...) CHECK(::test::throws<error>([&] { static_cast<void>(__VA_ARGS__); }))
