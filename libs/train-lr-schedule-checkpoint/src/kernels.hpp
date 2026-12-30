#pragma once

#include <cstddef>
#include <span>

namespace trs::detail {

// Both kernels use the same reduction tree. Squaring a binary32 in
// binary64 is exact, so FMA and separate multiply/add agree.
static inline double finish_norm(const double* lanes, std::span<const float> tail) noexcept {
    double sum = 0;
    for (std::size_t i = 0; i < 16; ++i) {
        sum += lanes[i];
    }
    for (double value : tail) {
        sum += value * value;
    }
    return sum;
}

#ifdef TRS_HAS_AVX2
double sum_squared_avx2(std::span<const float> gradient) noexcept;
void scale_avx2(std::span<float> gradient, double coefficient) noexcept;
#endif

} // namespace trs::detail
