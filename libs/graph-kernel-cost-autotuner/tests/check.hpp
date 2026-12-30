#pragma once

#include <cstdio>
#include <cstdlib>

namespace test {

inline void check(bool value, const char* expression, const char* file, int line) {
    if (!value) {
        std::fprintf(stderr, "%s:%d failed: %s\n", file, line, expression);
        std::abort();
    }
}

template<class Error, class Action>
bool rejects(Action action) {
    try {
        action();
    } catch (const Error&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
