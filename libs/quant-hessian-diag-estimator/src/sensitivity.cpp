#include "qhess/sensitivity.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace qhess {
namespace {

// A b-bit grid has 2^b - 1 intervals from -scale to +scale. The positive
// reconstruction magnitudes are the odd multiples of scale / intervals.
double residual(double magnitude, double normalized, double scale, double intervals) {
    const double index = 2.0 * std::floor(normalized * (0.5 * intervals)) + 1.0;
    return std::abs(magnitude - (index / intervals) * scale);
}

ErrorCurve contribution(double magnitude, double h, double scale) {
    if (scale == 0 || h == 0 || magnitude == scale) {
        return {};
    }
    const double normalized = magnitude / scale;
    const double r1 = scale - magnitude;
    // Every coarser point is also representable on the next grid. Retain it
    // if rounding at a cell boundary put the new candidate slightly farther away.
    const double r2 = std::min(r1, residual(magnitude, normalized, scale, 3));
    const double r4 = std::min(r2, residual(magnitude, normalized, scale, 15));
    const double r8 = std::min(r4, residual(magnitude, normalized, scale, 255));
    const double e1 = h * r1 * r1;
    const double e2 = h * r2 * r2;
    // The mixed error can fit even when the one-bit term alone overflows.
    const double mixed = std::isfinite(e1) ? std::midpoint(e1, e2)
                                           : (0.5 * r1) * h * r1 + 0.5 * e2;
    return {mixed, e2, h * r4 * r4, h * r8 * r8};
}

} // namespace

Sensitivity estimate_sensitivity(std::span<const double> weights, std::span<const double> diagonal,
                                 std::span<ErrorCurve> per_weight, std::size_t group_size) {
    if (weights.empty() || weights.size() != diagonal.size() ||
        (!per_weight.empty() && per_weight.size() != weights.size())) {
        throw std::invalid_argument("expected a nonempty weight array and matching dimensions");
    }
    if (group_size == 0) {
        group_size = weights.size();
    }

    Sensitivity result{weights.size(), {}};
    for (std::size_t start = 0; start < weights.size();) {
        const auto end = start + std::min(group_size, weights.size() - start);
        double scale = 0;
        for (std::size_t j = start; j < end; ++j) {
            if (!std::isfinite(weights[j]) || !std::isfinite(diagonal[j]) || diagonal[j] < 0) {
                throw std::invalid_argument("expected finite weights and finite nonnegative curvature");
            }
            scale = std::max(scale, std::abs(weights[j]));
        }
        for (std::size_t j = start; j < end; ++j) {
            const auto curve = contribution(std::abs(weights[j]), diagonal[j], scale);
            if (!per_weight.empty()) {
                per_weight[j] = curve;
            }
            for (std::size_t b = 0; b < curve.size(); ++b) {
                result.error[b] += curve[b];
            }
        }
        start = end;
    }
    if (!std::isfinite(result.sensitivity_score())) {
        throw std::overflow_error("sensitivity overflow");
    }
    return result;
}

ErrorCurve Sensitivity::delta_error_per_byte() const {
    if (weight_count == 0) {
        throw std::invalid_argument("weight count must be positive");
    }
    ErrorCurve delta{};
    for (std::size_t i = 0; i < error.size(); ++i) {
        if (!std::isfinite(error[i]) || error[i] < 0 || (i > 0 && error[i] > error[i - 1])) {
            throw std::invalid_argument("errors must be finite, nonnegative and nonincreasing");
        }
        if (i > 0) {
            const double bytes = static_cast<double>(weight_count) * ((bitwidths[i] - bitwidths[i - 1]) / 8.0);
            delta[i] = (error[i - 1] - error[i]) / bytes;
            if (!std::isfinite(delta[i])) {
                throw std::overflow_error("error per byte overflow");
            }
        }
    }
    return delta;
}

} // namespace qhess
