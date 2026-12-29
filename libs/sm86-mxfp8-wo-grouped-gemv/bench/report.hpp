// SPDX-License-Identifier: MIT
#pragma once

#include "../tests/data.hpp"

#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>

namespace bench {

inline void header() {
    std::cout << "M,N,K_a,K_b,fused_us,unfused_us,speedup,fused_GB/s,unfused_GB/s\n"
              << std::fixed << std::setprecision(3);
}

inline void verify(const std::vector<float>& fused, const std::vector<float>& unfused) {
    if (fused.size() != unfused.size()) {
        throw std::runtime_error("Output size mismatch");
    }
    for (std::size_t i = 0; i < fused.size(); ++i) {
        if (!std::isfinite(fused[i])) {
            throw std::runtime_error("Nonfinite benchmark result");
        }
        test::equal(unfused[i], fused[i], i);
    }
}

// Alternate which path goes first. Timers return microseconds per call.
template<class Timer>
void report(mxfp8::Shape s, Timer time) {
    std::array<double, 5> fused{}, unfused{};
    for (std::size_t i = 0; i < fused.size(); ++i) {
        if (i % 2 == 0) {
            fused[i] = time(true);
            unfused[i] = time(false);
        } else {
            unfused[i] = time(false);
            fused[i] = time(true);
        }
    }
    std::sort(fused.begin(), fused.end());
    std::sort(unfused.begin(), unfused.end());
    const double f = fused[fused.size() / 2];
    const double u = unfused[unfused.size() / 2];
    const auto k = static_cast<std::size_t>(s.k_a) + s.k_b;
    const auto output = static_cast<std::size_t>(s.m) * s.n * sizeof(float);
    const auto bytes = s.n * k + s.n * k / 32 + s.m * k * sizeof(float) + 2 * output;
    std::cout << s.m << ',' << s.n << ',' << s.k_a << ',' << s.k_b << ','
              << f << ',' << u << ',' << u / f << ','
              << bytes / (1000.0 * f) << ',' << (bytes + 4 * output) / (1000.0 * u)
              << std::endl;
}

} // namespace bench
