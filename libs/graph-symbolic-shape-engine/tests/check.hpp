#pragma once

#include <symshape/shape.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace test {

[[noreturn]] inline void fail(const char* expr, const char* file, int line) {
    std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expr);
    std::abort();
}

inline bool matches(const symshape::Result<symshape::ResolvedShape>& result,
                    std::initializer_list<symshape::Int> expected) {
    if (!result) return false;
    const auto dims = result.value.extents();
    return std::equal(dims.begin(), dims.end(), expected.begin(), expected.end());
}

template<class T>
bool failed(const symshape::Result<T>& result, symshape::Error error,
            std::size_t axis = symshape::no_axis) {
    return !result && result.error == error && result.axis == axis;
}

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)
