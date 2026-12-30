#ifndef GPVM_TEST_SUPPORT_HPP
#define GPVM_TEST_SUPPORT_HPP

#include <cstdlib>
#include <iostream>

namespace gpvm_test_support {

inline void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "test failure: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace gpvm_test_support

#endif
