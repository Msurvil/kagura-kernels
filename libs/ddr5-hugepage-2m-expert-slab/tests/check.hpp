// SPDX-License-Identifier: MIT
#pragma once

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string_view>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
    std::abort(); \
} } while (false)

template<class Exception, class Function>
void expect_throw(Function function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

struct test_case {
    std::string_view name;
    void (*run)();
};

template<std::size_t N>
int run_case(int argc, char** argv, const test_case (&cases)[N]) {
    CHECK(argc == 2);
    for (const auto& test : cases) {
        if (test.name == argv[1]) {
            try {
                test.run();
                return 0;
            } catch (const std::exception& error) {
                std::fprintf(stderr, "%s: %s\n", argv[1], error.what());
                return 1;
            }
        }
    }
    std::fprintf(stderr, "unknown case: %s\n", argv[1]);
    return 1;
}
