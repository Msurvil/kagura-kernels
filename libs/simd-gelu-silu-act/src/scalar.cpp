#include "kernel.hpp"

#include <cmath>
#include <limits>
#include <numbers>

namespace simd_act::detail {
namespace {
template<Op op>
float activate(double x) noexcept {
    if constexpr (op == Op::Relu2)
        return x <= 0 ? 0.0f : static_cast<float>(x * x);
    if (x == -std::numeric_limits<double>::infinity()) return -0.0f;
    if constexpr (op == Op::Erf)
        return static_cast<float>(0.5 * x * std::erfc(-x / std::numbers::sqrt2));
    double z = x;
    if constexpr (op == Op::Quick) z = 1.702 * x;
    if constexpr (op == Op::Tanh)
        z = 2 * std::sqrt(2 / std::numbers::pi) * x * (1 + 0.044715 * x * x);
    const double e = std::exp(-std::abs(z));
    return static_cast<float>((x < 0 ? x * e : x) / (1 + e));
}
} // namespace

template<Element T>
void scalar(Op op, Layout layout, const T* x, const T* up, T* out, std::size_t n) noexcept {
    select(op, layout, [=]<Op fn, Layout form> {
        for (std::size_t i = 0; i < n; ++i) {
            const auto gate = static_cast<float>(x[form == Layout::Pairs ? 2 * i : i]);
            float result = activate<fn>(gate);
            if constexpr (form == Layout::Split) result *= static_cast<float>(up[i]);
            if constexpr (form == Layout::Pairs) result *= static_cast<float>(x[2 * i + 1]);
            out[i] = T(result);
        }
    });
}

template void scalar<float>(Op, Layout, const float*, const float*, float*, std::size_t) noexcept;
template void scalar<bf16>(Op, Layout, const bf16*, const bf16*, bf16*, std::size_t) noexcept;
} // namespace simd_act::detail
