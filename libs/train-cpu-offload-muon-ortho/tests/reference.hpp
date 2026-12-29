#pragma once

#include "support.hpp"

namespace test {

// Independent unblocked evaluation. Always form the left Gram, including for
// tall inputs, and expand the two products GX and G(GX) separately.
template<class Real>
std::vector<Real> reference_project(size_t m, size_t n, std::span<const float> input,
                                    float epsilon) {
    std::vector<Real> x(input.begin(), input.end());
    const auto divisor = static_cast<Real>(norm(input) + epsilon);
    for (auto& v : x) {
        v /= divisor;
    }
    std::vector<Real> g(m * m), gx(m * n), ggx(m * n);
    auto multiply = [&](const auto& src, auto& dst) {
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < n; ++j) {
                Real sum = 0;
                for (size_t t = 0; t < m; ++t) {
                    sum += g[i * m + t] * src[t * n + j];
                }
                dst[i * n + j] = sum;
            }
        }
    };
    for (int step = 0; step < 5; ++step) {
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < m; ++j) {
                Real sum = 0;
                for (size_t t = 0; t < n; ++t) {
                    sum += x[i * n + t] * x[j * n + t];
                }
                g[i * m + j] = sum;
            }
        }
        multiply(x, gx);
        multiply(gx, ggx);
        for (size_t i = 0; i < m * n; ++i) {
            x[i] = Real(3.4445) * x[i] - Real(4.7750) * gx[i] + Real(2.0315) * ggx[i];
        }
    }
    return x;
}

} // namespace test
