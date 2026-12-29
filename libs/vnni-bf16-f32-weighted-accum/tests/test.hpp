#pragma once

#include <vnni/weighted_accum.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace test {

constexpr std::array backends{vnni::Backend::scalar, vnni::Backend::avx2,
                              vnni::Backend::avx_vnni, vnni::Backend::automatic};

[[noreturn]] inline void fail(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expression);
    std::exit(1);
}

inline void compare(std::uint32_t actual, std::uint32_t expected, std::size_t index,
                    const char* file, int line) {
    if (actual != expected) {
        std::fprintf(stderr, "%s:%d: element %zu: got %08x, expected %08x\n", file, line, index,
                     static_cast<unsigned>(actual), static_cast<unsigned>(expected));
        std::exit(1);
    }
}

inline std::string_view name(int argc, char** argv) {
    if (argc != 2) {
        fail(__FILE__, __LINE__, "expected a single test name");
    }
    return argv[1];
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) test::fail(__FILE__, __LINE__, #expr); } while (false)
#define CHECK_BITS(actual, expected, index) \
    test::compare((actual), (expected), (index), __FILE__, __LINE__)
