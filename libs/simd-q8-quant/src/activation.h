// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <limits>

namespace simd_q8::detail {

// exp(z) = 2^k * exp(r). Adding 1.5 * 2^23 rounds z/ln(2) to a
// whole number k. Include the exponent bias so the low bits encode 2^k.
inline constexpr float bias = 0x1.8p23f + 127.0f;
inline constexpr float log2e = 0x1.715476p0f;
inline constexpr float ln2 = 0x1.62e43p-1f;
// On |r| <= 0.3466, approximate r^6 by 0.09*r^4. This keeps the
// absolute error of the sixth term below 6.1e-7 before rounding.
inline constexpr float fourth = 1.0f / 24 + 0.09f / 720;
inline constexpr float min_gate = -87.0f;
inline constexpr float max_gate = 18.0f;  // 1 + exp(-18) rounds to one.

inline float negative_tail(float x) noexcept {
    // For x < -87 the denominator may overflow, even when SiLU is normal.
    if (std::isnan(x)) return 0.0f;
    if (x < -110.0f) return -0.0f;
    return static_cast<float>(static_cast<double>(x) * std::exp(static_cast<double>(x)));
}

inline float finite_or_zero(float x, float limit = std::numeric_limits<float>::max()) noexcept {
    if (std::isnan(x)) return 0.0f;
    if (x > limit) return limit;
    if (x < -limit) return -limit;
    return x;
}

}  // namespace simd_q8::detail
