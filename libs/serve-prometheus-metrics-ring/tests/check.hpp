#pragma once

#include <cstdlib>
#include <iostream>
#include <source_location>
#include <stdexcept>

namespace test {

inline void check(bool passed, std::source_location where = std::source_location::current()) {
    if (!passed) {
        std::cerr << where.file_name() << '(' << where.line() << ") check failed\n";
        std::exit(EXIT_FAILURE);
    }
}

template<class F>
void rejects(F&& action, std::source_location where = std::source_location::current()) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    test::check(false, where);
}

} // namespace test
