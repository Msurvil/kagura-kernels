#pragma once

#include <graph_alias/verifier.hpp>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ga = graph_alias;

namespace test_support {

inline void expect(bool pass, const char* text, const char* file, int line) {
    if (!pass) {
        std::fprintf(stderr, "%s(%d) failed  %s\n", file, line, text);
        std::abort();
    }
}

template<class Error, class Function>
bool throws(Function f) {
    try {
        f();
    } catch (const Error&) {
        return true;
    }
    return false;
}

} // namespace test_support

#define CHECK(...) ::test_support::expect(bool((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
#define CHECK_THROWS(type, ...) CHECK(::test_support::throws<type>([&] { (void)(__VA_ARGS__); }))
