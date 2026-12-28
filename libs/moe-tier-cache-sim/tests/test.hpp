// SPDX-License-Identifier: MIT
#pragma once
#include <cstdlib>
#include <exception>
#include <iostream>

inline void check(bool ok, const char* expression, int line) {
    if (!ok) {
        std::cerr << "line " << line << " failed: " << expression << '\n';
        std::exit(1);
    }
}

#define CHECK(...) check((__VA_ARGS__), #__VA_ARGS__, __LINE__)

template<class E, class Fn>
void raises(Fn fn) {
    try {
        fn();
    } catch (const E&) {
        return;
    }
    CHECK(false);
}
