#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <span>
#include <type_traits>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) failed: %s\n", file, line, expression);
    std::abort();
}

template<class T>
bool matches(std::span<const T> actual, std::initializer_list<std::type_identity_t<T>> expected) {
    return std::equal(actual.begin(), actual.end(), expected.begin(), expected.end());
}

} // namespace test

// Keep checks active in Release builds. Variadic for braced initializer lists.
#define CHECK(...) do { if (!(__VA_ARGS__)) test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
