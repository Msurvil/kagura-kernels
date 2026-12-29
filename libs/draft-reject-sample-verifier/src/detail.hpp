#pragma once

#include "draft_reject/distribution.hpp"

#include <cmath>
#include <stdexcept>

namespace draft_reject::detail {

inline std::size_t checked_size(std::size_t n) {
    if (n == 0 || n > max_vocabulary) {
        throw std::invalid_argument("vocabulary must be between 1 and 131072");
    }
    return n;
}

template<bool residual>
inline double weight(const double* p, const double* q, std::size_t i) noexcept {
    if constexpr (residual) {
        // Branch-free max(0, d). Doubling and halving positive differences
        // are exact here because the probabilities lie in [0, 1].
        const double d = p[i] - q[i];
        return (d + std::abs(d)) * 0.5;
    }
    return p[i];
}

// Keep enough exponent range for a near-cancelling product of two
// binary64 numbers, even when the original mass is subnormal.
inline double comparison_scale(double mass) noexcept {
    return mass < 0x1p-900 ? 0x1p1000 : 1.0;
}

// Find the first full block whose last value exceeds the exact product
// unit * mass. A fused comparison avoids rounding the product onto a boundary.
template<std::size_t width>
inline std::size_t locate(const double* cdf, std::size_t n, double unit, double mass,
                          double scale = 1.0) noexcept {
    std::size_t first = 0;
    std::size_t last = n / width;
    while (first < last) {
        const std::size_t mid = first + (last - first) / 2;
        if (std::fma(-unit, mass * scale, cdf[(mid + 1) * width - 1] * scale) > 0.0) {
            last = mid;
        } else {
            first = mid + 1;
        }
    }
    return first * width;
}

double prefix_scalar(const double* p, const double* q, double* cdf, std::size_t n) noexcept;

#if defined(DRAFT_REJECT_HAS_AVX2)
double prefix_avx2(const double* p, const double* q, double* cdf, std::size_t n) noexcept;
Token inverse_avx2(const double* cdf, std::size_t n, double unit, double mass) noexcept;
#endif

} // namespace draft_reject::detail
