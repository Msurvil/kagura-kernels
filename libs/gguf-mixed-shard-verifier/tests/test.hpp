#pragma once

#include "synthetic.hpp"

#include <iostream>

namespace test {

inline void require(bool ok, const char* expr, int line) {
    if (!ok) {
        throw std::runtime_error("line " + std::to_string(line) + " failed: " + expr);
    }
}

template<class Fn>
void rejects(gsv::Code expected, Fn&& fn) {
    try {
        fn();
    } catch (const gsv::Error& e) {
        if (expected == e.code()) {
            return;
        }
        throw std::runtime_error(std::string("unexpected diagnostic: ") + e.what());
    }
    throw std::runtime_error("accepted invalid input");
}

template<class Fn>
int run(Fn&& fn) {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

} // namespace test

#define CHECK(expr) ::test::require(static_cast<bool>(expr), #expr, __LINE__)
