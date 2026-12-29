#pragma once

#include "parity/kernels.hpp"

#include <cmath>
#include <stdexcept>

namespace parity::detail {
#ifndef PARITY_SIMD
#define PARITY_SIMD 0
#endif
#ifndef PARITY_VNNI
#define PARITY_VNNI 0
#endif

inline void validate_matrix(std::size_t n, std::size_t k, std::size_t m) {
    if (k == 0 ? n != 0 : (n % k != 0 || n / k != m))
        throw std::invalid_argument("matrix size must equal output size times vector size");
}

inline float decode(float f) noexcept { return f; }
inline float decode(Fp16 f) noexcept { return f.to_float(); }
inline float decode(Bf16 f) noexcept { return f.to_float(); }

template<class T>
static float finish_dot(const float* s, std::span<const T> a, std::span<const T> b,
                        std::size_t pos) noexcept {
    float sum = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
    for (; pos < a.size(); ++pos)
        sum = std::fma(decode(a[pos]), decode(b[pos]), sum);
    return sum;
}

template<class W, class X = W>
using DotFn = float (*)(std::span<const W>, std::span<const X>) noexcept;
using IntFn = std::int32_t (*)(const std::int8_t*, const std::uint8_t*) noexcept;

template<IntFn centered_dot>
float scaled_dot(std::span<const WeightBlock> w, std::span<const ActivationBlock> x) noexcept {
    double sum = 0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        const auto integer = centered_dot(w[i].values.data(), x[i].values.data());
        sum += static_cast<double>(integer) * w[i].scale * x[i].scale;
    }
    return static_cast<float>(sum);
}

#if PARITY_SIMD
float simd_dot(std::span<const float>, std::span<const float>) noexcept;
float simd_dot(std::span<const Fp16>, std::span<const Fp16>) noexcept;
float simd_dot(std::span<const Bf16>, std::span<const Bf16>) noexcept;
std::int32_t avx2_raw(const std::int8_t*, const std::uint8_t*) noexcept;
float avx2_scaled(std::span<const WeightBlock>, std::span<const ActivationBlock>) noexcept;
#endif
#if PARITY_VNNI
std::int32_t vnni_raw(const std::int8_t*, const std::uint8_t*) noexcept;
float vnni_scaled(std::span<const WeightBlock>, std::span<const ActivationBlock>) noexcept;
#endif
} // namespace parity::detail
