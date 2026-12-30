#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace test {

[[noreturn]] inline void fail(const char* condition, const char* file, int line) {
    std::fprintf(stderr, "%s:%d check failed: %s\n", file, line, condition);
    std::abort();
}

template<class Error = std::invalid_argument, class Function>
bool rejects(Function fn) {
    try {
        fn();
    } catch (const Error&) {
        return true;
    }
    return false;
}

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) { ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } } while (false)
