#pragma once

#include "wave_split/planner.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "%s:%d failed: %s\n", __FILE__, __LINE__, #condition); \
        std::abort(); \
    } \
} while (false)

namespace test {

using namespace wave_split;

inline constexpr std::array algorithms{
    Algorithm::token_order, Algorithm::frequency, Algorithm::set_cover
};

}  // namespace test
