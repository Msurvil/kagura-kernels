#pragma once

#include <cstdio>
#include <cstdlib>

#define CHECK(...) do { \
    if (!(__VA_ARGS__)) { \
        std::fprintf(stderr, "Check failed in %s at line %d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
        std::abort(); \
    } \
} while (false)

template<class Error, class Function>
void expect_throw(Function function) {
    try {
        function();
    } catch (const Error&) {
        return;
    }
    CHECK(false);
}
