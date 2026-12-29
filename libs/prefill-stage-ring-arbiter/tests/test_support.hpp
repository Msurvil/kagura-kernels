#pragma once

#include <cstdio>
#include <cstdlib>

inline void require_condition(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
  }
}
