#pragma once

#include <cstdlib>
#include <iostream>
#include <string_view>

inline void require_test(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}
