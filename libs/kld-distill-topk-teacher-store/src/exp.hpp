// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace kld::detail {

// Arguments are <= 0 for softmax, < 17 for rounded teacher weights. Use x = k*log(2) + r, |r| <= log(2)/2.
// Splitting log(2) keeps the reduction accurate even near underflow. The
// degree-13 Taylor remainder on this interval is below 6e-18.
inline constexpr double log2e = 1.4426950408889634;
inline constexpr double ln2_high = 0.6931471805599453;
inline constexpr double ln2_low = 2.3190468138462996e-17;

template<class Value, class Broadcast, class Fma>
inline Value reduced_exp(Value x, Value k, Broadcast splat, Fma madd) {
    auto r = madd(k, splat(-ln2_high), x);
    r = madd(k, splat(-ln2_low), r);
    auto y = splat(1.0 / 6227020800.0);
    y = madd(y, r, splat(1.0 / 479001600.0));
    y = madd(y, r, splat(1.0 / 39916800.0));
    y = madd(y, r, splat(1.0 / 3628800.0));
    y = madd(y, r, splat(1.0 / 362880.0));
    y = madd(y, r, splat(1.0 / 40320.0));
    y = madd(y, r, splat(1.0 / 5040.0));
    y = madd(y, r, splat(1.0 / 720.0));
    y = madd(y, r, splat(1.0 / 120.0));
    y = madd(y, r, splat(1.0 / 24.0));
    y = madd(y, r, splat(1.0 / 6.0));
    y = madd(y, r, splat(0.5));
    y = madd(y, r, splat(1.0));
    return madd(y, r, splat(1.0));
}

inline double power2(int k) {
    return std::bit_cast<double>(static_cast<std::uint64_t>(k + 1023) << 52);
}

inline double exp_bounded(double x) {
    if (x < -746.0) return 0.0;
    const double k = std::floor(x * log2e + 0.5);
    const double y = reduced_exp(x, k, [](double a) { return a; },
        [](double a, double b, double c) { return std::fma(a, b, c); });
    const int e = static_cast<int>(k);
    if (e < -1022) return (y * power2(e + 1022)) * power2(-1022);
    return y * power2(e);
}
} // namespace kld::detail
