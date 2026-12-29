// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include "exp.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace kld::detail {
namespace {
double maximum(const float* x, std::size_t n) {
    double m = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) throw std::invalid_argument("nonfinite student logit");
        m = std::max(m, static_cast<double>(x[i]));
    }
    return m;
}

Stats weights(const float* x, double* out, std::size_t n, double m, double inv_t) {
    double mass[4]{}, shifted[4]{};
    const auto end = n - n % 4;
    for (std::size_t i = 0; i < end; ++i) {
        const double z = (x[i] - m) * inv_t;
        out[i] = exp_bounded(z);
        mass[i % 4] += out[i];
        shifted[i % 4] += z;
    }
    Stats s{(mass[0] + mass[1]) + (mass[2] + mass[3]),
            (shifted[0] + shifted[1]) + (shifted[2] + shifted[3])};
    for (std::size_t i = end; i < n; ++i) {
        const double z = (x[i] - m) * inv_t;
        out[i] = exp_bounded(z);
        s.mass += out[i];
        s.sum_shifted += z;
    }
    return s;
}

void gradient(double* w, const double* p, std::size_t n,
              double scale, double bias, double inv_t) {
    for (std::size_t i = 0; i < n; ++i)
        w[i] = (w[i] * scale - (p ? p[i] : bias)) * inv_t;
}
} // namespace
const Kernels scalar{maximum, weights, gradient};
} // namespace kld::detail
