#pragma once

#include "vision_plan/planner.hpp"

#include <cstdio>
#include <cstdlib>

// Keep checks active in optimized builds.
#define CHECK(...) do {                                                        \
    if (!(__VA_ARGS__)) {                                                      \
        std::fprintf(stderr, "%s:%d check failed: %s\n",                       \
                     __FILE__, __LINE__, #__VA_ARGS__);                        \
        std::abort();                                                          \
    }                                                                          \
} while (false)

namespace example {

inline constexpr vision_plan::Config config{
    {12288, 5120, 768, 1024}, 8, 64, 160, 12
};
inline constexpr vision_plan::Residency text{320, 42};
inline constexpr vision_plan::VisionPeak image{896, 452};

} // namespace example
