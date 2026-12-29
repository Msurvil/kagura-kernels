#pragma once

#include "shmipc/endpoint.hpp"
#include "../support/name.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <thread>

namespace test {

inline void require(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) failed check %s\n", file, line, expression);
        std::abort();
    }
}

template<class Action>
bool throws(Action action) {
    try {
        action();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

template<class Check>
bool eventually(Check check, std::chrono::milliseconds limit) {
    const auto end = std::chrono::steady_clock::now() + limit;
    do {
        if (check()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < end);
    return check();
}

} // namespace test

#define CHECK(expr) ::test::require(static_cast<bool>(expr), #expr, __FILE__, __LINE__)
