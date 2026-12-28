// SPDX-License-Identifier: MIT
#pragma once

#include <stdexcept>
#include <string>

#define CHECK(...) do { \
    if (!(__VA_ARGS__)) throw std::runtime_error(std::string(__FILE__) + ":" + \
        std::to_string(__LINE__) + " failed " #__VA_ARGS__); \
} while (false)

template<class Exception, class Function>
void expect_throw(Function f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception");
}
