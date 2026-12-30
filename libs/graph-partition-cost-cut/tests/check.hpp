#pragma once

#include <cstdio>
#include <cstdlib>

namespace check {

inline void require(bool passed, const char* expression, const char* file, int line) {
    if (!passed) {
        std::fprintf(stderr, "%s(%d) failed: %s\n", file, line, expression);
        std::abort();
    }
}

} // namespace check

#define CHECK(...) ::check::require(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
