// SPDX-License-Identifier: MIT
#pragma once

#include <stdexcept>
#include <string>

#define CHECK(...) do { \
    if (!(__VA_ARGS__)) throw std::runtime_error(std::string(__FILE__) + ":" + \
        std::to_string(__LINE__) + " check failed: " #__VA_ARGS__); \
} while (false)

template<class Error, class F>
void expect_error(F&& operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception was not thrown");
}
