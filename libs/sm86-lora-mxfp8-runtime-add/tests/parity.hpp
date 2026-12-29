#pragma once

#include "sm86_lora/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace test {

inline void compare(const std::vector<float>& got, const std::vector<float>& expected,
                    int m, int r) {
    using sm86_lora::N;
    float worst = 0;
    for (int i = 0; i < m * N; ++i) {
        const float error = std::abs(got[i] - expected[i]);
        // Tree and sequential FP32 accumulation differ, particularly near zero.
        if (!(error <= 5e-5f + 2e-5f * std::abs(expected[i]))) {
            std::fprintf(stderr, "M=%d r=%d y[%d,%d] actual=%.9g reference=%.9g\n",
                         m, r, i / N, i % N, got[i], expected[i]);
            std::exit(EXIT_FAILURE);
        }
        worst = std::max(worst, error);
    }
    std::printf("M=%d r=%d max_abs_error=%.8g\n", m, r, worst);
}

} // namespace test
