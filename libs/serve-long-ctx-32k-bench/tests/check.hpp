#pragma once

#include <cstdlib>
#include <iostream>

#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << __FILE__ << ':' << __LINE__ << " check failed: " << #expr << '\n'; \
    std::abort(); \
} } while (false)

template<class Exception, class Operation>
bool throws(Operation operation) {
    try {
        operation();
    } catch (const Exception&) {
        return true;
    }
    return false;
}
