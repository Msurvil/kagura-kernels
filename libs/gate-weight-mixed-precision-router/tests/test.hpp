#pragma once

#include <cmath>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    std::string(__FILE__) + "(" + std::to_string(__LINE__) + ") failed " #__VA_ARGS__); \
} while (false)

inline bool near(double a, double b) {
    return std::abs(a - b) < 1e-10;
}

template<class Func>
void expect_error(Func f) {
    try {
        f();
    } catch (const std::logic_error&) {
        return;
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("Expected an exception");
}

struct Test {
    std::string_view name;
    void (*run)();
};

inline int run_test(int argc, char** argv, std::initializer_list<Test> tests) {
    try {
        if (argc == 2) {
            for (const auto& test : tests) {
                if (test.name == argv[1]) {
                    test.run();
                    return 0;
                }
            }
        }
        throw std::invalid_argument("Unknown test name");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
