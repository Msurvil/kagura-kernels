#pragma once

#include <rope/rope.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s(%d) check failed %s\n", file, line, expression);
    std::exit(EXIT_FAILURE);
}

inline void near(double actual, double expected, double tolerance,
                 const char* file, int line, const char* expression) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::fprintf(stderr, "actual %.17g, expected %.17g +/- %.4g\n", actual, expected, tolerance);
        test::fail(file, line, expression);
    }
}

template<class Exception, class Function>
void throws(Function function, const char* file, int line, const char* expression) {
    try {
        function();
    } catch (const Exception&) {
        return;
    } catch (...) {
        test::fail(file, line, "unexpected exception type");
    }
    test::fail(file, line, expression);
}

inline std::vector<float> inputs(std::size_t count, std::uint32_t seed = 12345) {
    std::vector<float> data(count);
    for (auto& x : data) {
        seed = seed * 1664525u + 1013904223u;
        x = static_cast<float>(seed >> 8) * 0x1p-23f - 1.0f;
    }
    return data;
}

inline constexpr rope::Layout layouts[] = {rope::Layout::interleaved, rope::Layout::half_split};
inline constexpr rope::Scaling modes[] = {
    rope::Scaling::base, rope::Scaling::linear, rope::Scaling::ntk_aware,
    rope::Scaling::ntk_by_parts, rope::Scaling::yarn
};

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) test::fail(__FILE__, __LINE__, #__VA_ARGS__); } while (false)
#define NEAR(actual, expected, tolerance) \
    test::near((actual), (expected), (tolerance), __FILE__, __LINE__, #actual)
#define THROWS(type, ...) \
    test::throws<type>([&] { static_cast<void>(__VA_ARGS__); }, __FILE__, __LINE__, #__VA_ARGS__)
