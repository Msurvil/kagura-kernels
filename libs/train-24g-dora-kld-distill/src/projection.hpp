#pragma once

#include "detail.hpp"
#include "lanes.hpp"

#include <stdexcept>

namespace dora::detail {
namespace {

template<class V>
double dot(std::size_t n, const double* a, const double* b) {
    return reduce<V>(n, [=](std::size_t i, auto sum) {
        using T = decltype(sum);
        return madd(load<T>(a + i), load<T>(b + i), sum);
    });
}

template<class V>
void add_scaled(std::size_t n, double* out, const double* x, double scale) {
    transform<V>(n, out, out, [=](std::size_t i, auto y) {
        return madd(scale, load<decltype(y)>(x + i), y);
    });
}

// Form and normalize a single direction. Rescale before squaring again if
// the sum of squares overflowed or lost precision in the subnormal range.
template<class V>
double direction(const Weights& w, std::size_t j, double* u) {
    const auto n = w.inputs;
    std::copy_n(w.base.data() + j * n, n, u);
    if (w.scale != 0.0) {
        for (std::size_t k = 0; k < w.rank; ++k) {
            const double coefficient = w.scale * w.a[j * w.rank + k];
            add_scaled<V>(n, u, w.b.data() + k * n, coefficient);
        }
    }

    double square = dot<V>(n, u, u);
    double factor = 1.0;
    if (!std::isnormal(square)) {
        factor = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(u[i])) throw std::domain_error("nonfinite direction");
            factor = std::max(factor, std::abs(u[i]));
        }
        if (factor == 0.0) throw std::domain_error("zero direction");
        transform<V>(n, u, u, [=](std::size_t, auto v) { return v / factor; });
        square = dot<V>(n, u, u);
    }
    const double length = std::sqrt(square);
    const double norm = length * factor;
    if (!std::isfinite(norm)) throw std::domain_error("unrepresentable column norm");
    scale_in_place<V>(n, u, 1.0 / length);
    return norm;
}

template<class V>
void effective_impl(const Weights& w, double* matrix) {
    for (std::size_t j = 0; j < w.outputs; ++j) {
        double* column = matrix + w.inputs * j;
        direction<V>(w, j, column);
        scale_in_place<V>(w.inputs, column, w.magnitude[j]);
    }
}

template<class V>
void forward_impl(const Weights& w, const double* x, double* y, double* u) {
    for (std::size_t j = 0; j < w.outputs; ++j) {
        direction<V>(w, j, u);
        y[j] = w.magnitude[j] * dot<V>(w.inputs, x, u);
    }
}

template<class V>
void backward_impl(const Weights& w, const double* x, const double* dy,
                   Gradients g, double* u, NormGradient mode) {
    const auto n = w.inputs;
    std::fill(g.dx.begin(), g.dx.end(), 0.0);
    std::fill(g.db.begin(), g.db.end(), 0.0);
    if (w.scale == 0.0) std::fill(g.da.begin(), g.da.end(), 0.0);

    for (std::size_t j = 0; j < w.outputs; ++j) {
        const double norm = direction<V>(w, j, u);
        const double projection = dot<V>(n, x, u);
        const double upstream = w.magnitude[j] * dy[j];
        g.dm[j] = dy[j] * projection;
        add_scaled<V>(n, g.dx.data(), u, upstream);
        if (w.rank == 0 || w.scale == 0.0) continue;

        // Reuse u for s * dL/dD_j. The exact Jacobian removes the
        // component parallel to u. Detaching the norm skips that term.
        const double factor = w.scale * (upstream / norm);
        const double parallel = mode == NormGradient::exact ? projection : 0.0;
        transform<V>(n, u, u, [=](std::size_t i, auto unit) {
            return factor * madd(-parallel, unit, load<decltype(unit)>(x + i));
        });
        for (std::size_t k = 0; k < w.rank; ++k) {
            const auto at = j * w.rank + k;
            g.da[at] = dot<V>(n, w.b.data() + k * n, u);
            add_scaled<V>(n, g.db.data() + k * n, u, w.a[at]);
        }
    }
}

} // namespace
} // namespace dora::detail
