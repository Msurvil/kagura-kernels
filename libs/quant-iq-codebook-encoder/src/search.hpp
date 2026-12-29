#pragma once

#include "lattice.hpp"

namespace iq::detail {

using search_fn = unsigned (*)(const double*) noexcept;

template<format F>
inline constexpr auto& masks = []() -> const auto& {
    if constexpr (F == format::ternary) {
        return ternary_masks;
    } else {
        return quaternary_masks;
    }
}();

search_fn select(format kind, backend requested) noexcept;

template<format F>
unsigned search_avx2(const double* costs) noexcept;

// Subtract the common error and divide by a positive scale. The remaining
// contribution of raising a lane from magnitude l to h is proportional
// to w * ((h+l) * scale - 2 * abs(x)). Signs can be optimized independently.
template<format F>
inline symbol nearest(const float* x, const float* weights, double scale, search_fn find) noexcept {
    double costs[vector_size];
    unsigned negative = 0;
    const double threshold = (F == format::ternary ? 1 : 4) * scale;
    for (unsigned k = 0; k < vector_size; ++k) {
        const double value = x[k];
        const double weight = weights ? weights[k] : 1.0;
        negative |= unsigned(value < 0) << k;
        costs[k] = weight * (threshold - 2 * (value < 0 ? -value : value));
    }
    return assign_signs<F>(find(costs), negative);
}

} // namespace iq::detail
