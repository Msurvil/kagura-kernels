// SPDX-License-Identifier: MIT
#pragma once

#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "Deterministic reductions require strict IEEE arithmetic. Disable fast-math."
#endif

#include "fp_deterministic_reduce.hpp"

#include <limits>

namespace fp_reduce::detail {

static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);

// One scalar state per SIMD lane. Finalization stays in the baseline object.
template<class T>
struct Lanes {
    static constexpr std::size_t width = 32 / sizeof(T);
    T sums[width];
    T errors[width];
};

// Four interleaved, balanced 16-leaf trees. 'pair' reads offsets i and i+4.
// In the scalar implementation each invocation computes one of the four trees.
template<class Pair, class Add>
inline auto block_trees(Pair pair, Add add) noexcept {
    const auto group = [&](int i) {
        return add(pair(i), pair(i + 8));
    };
    return add(add(group(0), group(16)), add(group(32), group(48)));
}

static inline double finish_block(const double* v) noexcept {
    return (v[0] + v[1]) + (v[2] + v[3]);
}

#ifdef FP_REDUCE_HAS_AVX2
Lanes<float> avx_neumaier(const float* x, std::size_t n) noexcept;
Lanes<double> avx_neumaier(const double* x, std::size_t n) noexcept;
double avx_sum_block(const float* x, const float*) noexcept;
double avx_dot_block(const float* x, const float* y) noexcept;
#endif

}  // namespace fp_reduce::detail
