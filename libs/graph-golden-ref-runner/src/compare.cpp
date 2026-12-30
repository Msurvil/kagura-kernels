#include "graph_golden/runner.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace graph_golden {
namespace {

// Preserve low-order contributions when the dot product nearly cancels.
struct Sum {
    double high = 0, low = 0;

    void add(double x) noexcept {
        const double next = high + x;
        low += std::abs(high) >= std::abs(x) ? (high - next) + x : (x - next) + high;
        high = next;
    }

    double value() const noexcept { return high + low; }
};

} // namespace

Report compare(std::span<const float> reference, std::span<const float> candidate,
               Tolerance limits) {
    if (reference.empty() || reference.size() != candidate.size())
        throw std::invalid_argument("comparison requires equal, nonempty tensors");
    if (!(limits.max_abs >= 0 && limits.min_cosine >= -1 && limits.min_cosine <= 1))
        throw std::invalid_argument("invalid comparison tolerance");

    Report result;
    Sum dot, xx, yy;
    for (Id i = 0; i < reference.size(); ++i) {
        const double x = reference[i], y = candidate[i];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            if (result.first_failure == npos) result.first_failure = i;
            result.first_nonfinite = result.worst_abs = result.worst_ulps = i;
            result.max_ulps = std::numeric_limits<std::uint32_t>::max();
            result.max_abs = std::numeric_limits<double>::infinity();
            result.cosine = std::numeric_limits<double>::quiet_NaN();
            return result;
        }
        const auto ulps = ulp_distance(reference[i], candidate[i]);
        const double error = std::abs(x - y);
        if (ulps > result.max_ulps) {
            result.max_ulps = ulps;
            result.worst_ulps = i;
        }
        if (error > result.max_abs) {
            result.max_abs = error;
            result.worst_abs = i;
        }
        if (result.first_failure == npos && (ulps > limits.max_ulps || error > limits.max_abs))
            result.first_failure = i;
        xx.add(x * x);
        yy.add(y * y);
        dot.add(x * y);
    }

    // Squared binary32 values and the product of both sums fit in binary64.
    if (result.max_ulps != 0) {
        const double norm = std::sqrt(xx.value() * yy.value());
        result.cosine = norm == 0 ? 0 : std::clamp(dot.value() / norm, -1.0, 1.0);
    }
    result.passed = result.first_failure == npos && result.cosine >= limits.min_cosine;
    return result;
}

} // namespace graph_golden
