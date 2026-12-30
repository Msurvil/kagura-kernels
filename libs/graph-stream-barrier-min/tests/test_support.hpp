#pragma once

#include <cstdlib>
#include <iostream>

namespace test_support {

inline void expect(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "test failure: " << message << '\n';
    std::exit(1);
  }
}

template <typename Left, typename Right>
inline void expect_equal(const Left& left, const Right& right,
                         const char* message) {
  expect(left == right, message);
}

}  // namespace test_support
