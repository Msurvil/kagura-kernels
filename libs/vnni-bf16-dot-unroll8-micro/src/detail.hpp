#pragma once

#include "vnni/gemv.hpp"

namespace vnni::detail {

inline float widen(float value) noexcept { return value; }
inline float widen(bf16 value) noexcept { return value.to_float(); }

template<class T>
double scalar_dot(const bf16* w, const T* x, std::size_t k) noexcept {
    double sum = 0;
    for (std::size_t i = 0; i < k; ++i) {
        // Both the conversion and the product are exact in binary64.
        sum += static_cast<double>(w[i].to_float()) * static_cast<double>(widen(x[i]));
    }
    return sum;
}

void run_avx2(shape dims, const bf16* w, const float* x, float* y, kernel impl) noexcept;
void run_avx2(shape dims, const bf16* w, const bf16* x, float* y, kernel impl) noexcept;

} // namespace vnni::detail
