#pragma once

#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace imatrix::detail {
namespace {

inline float widen(float value) noexcept { return value; }
inline float widen(std::uint16_t value) noexcept { return from_bf16(value); }

template<class T>
bool finite_tail(std::span<const T> values) noexcept {
    for (auto value : values)
        if (!std::isfinite(widen(value))) return false;
    return true;
}

// All products of two FP32 inputs are representable in FP64. Subtracting
// the larger addend from the rounded sum is exact (their ratio is <= 2).
// If the smaller addend cannot be recovered, save the old subtotal before
// rounding can erase any bits.
inline void exact_step(ExactSum& sum, double& subtotal, double term) noexcept {
    const double next = subtotal + term;
    if (next - std::max(subtotal, term) != std::min(subtotal, term)) {
        sum.add(subtotal);
        subtotal = term;
    } else {
        subtotal = next;
    }
}

// A square has at most 48 significant bits. Splitting it into two
// nonnegative 24-bit parts leaves room for thousands of additions at
// typical activation scales. BF16 squares already fit in 16 bits.
constexpr std::uint64_t high_mask = ~((std::uint64_t{1} << 29) - 1);

template<bool Exact, bool Variance, bool Peaks, class T>
inline void scalar_step(BatchState s, std::size_t j, T input, double reciprocal) noexcept {
    const double x = widen(input);
    const double square = x * x;
    if constexpr (Exact && std::is_same_v<T, float>) {
        const auto high = std::bit_cast<double>(std::bit_cast<std::uint64_t>(square) & high_mask);
        exact_step(s.exact[j], s.sums[j], high);
        exact_step(s.exact[j], s.low[j], square - high);
    } else if constexpr (Exact) {
        exact_step(s.exact[j], s.sums[j], square);
    } else {
        s.sums[j] += square;
    }
    if constexpr (Variance) {
        const double delta = x - s.means[j];
        s.means[j] += delta * reciprocal;
        s.m2[j] += delta * (x - s.means[j]);
    }
    if constexpr (Peaks) s.peaks[j] = std::max(s.peaks[j], std::abs(x));
}

// Resolve the three feature flags once, outside the token loop.
template<class T, class Kernel>
void dispatch(BatchState s, bool finite, Kernel kernel) {
    if (!finite) throw std::invalid_argument("non-finite activation");
    if (s.exact) {
        std::fill_n(s.sums, s.width, 0.0);
        if constexpr (std::is_same_v<T, float>) std::fill_n(s.low, s.width, 0.0);
    }
    auto select = [&]<bool Exact, bool Variance>() {
        if (s.peaks) kernel.template operator()<Exact, Variance, true>();
        else kernel.template operator()<Exact, Variance, false>();
    };
    if (s.exact) {
        if (s.means) select.template operator()<true, true>();
        else select.template operator()<true, false>();
    } else {
        if (s.means) select.template operator()<false, true>();
        else select.template operator()<false, false>();
    }
}

} // namespace
} // namespace imatrix::detail
