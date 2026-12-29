#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ortho {

Matrix orthonormalize(const Matrix& candidates, double relative_tolerance) {
    if (!candidates.rows() || !std::isfinite(relative_tolerance) ||
        relative_tolerance < 0 || relative_tolerance >= 1) {
        throw std::invalid_argument("expected positive dimension and tolerance in [0,1)");
    }
    detail::check_finite(candidates);
    const auto h = candidates.rows();
    const auto ops = detail::kernels(Backend::Scalar);
    const double tolerance = std::max(relative_tolerance, 32 * std::numeric_limits<double>::epsilon());
    std::vector<std::vector<double>> accepted;
    std::vector<double> v(h);
    for (std::size_t j = 0; j < candidates.cols() && accepted.size() < h; ++j) {
        double scale = 0;
        for (std::size_t i = 0; i < h; ++i) {
            scale = std::max(scale, std::abs(candidates(i, j)));
        }
        if (scale == 0) continue;
        // Normalize the scale before squaring to handle tiny and huge candidates alike.
        for (std::size_t i = 0; i < h; ++i) v[i] = candidates(i, j) / scale;
        const double original = std::sqrt(ops.dot(v, v));
        // Reorthogonalize once to suppress loss of orthogonality near dependence.
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& q : accepted) ops.axpy(v, q, -ops.dot(v, q));
        }
        const double norm = std::sqrt(ops.dot(v, v));
        if (norm <= tolerance * original) continue;
        for (double& x : v) x /= norm;
        accepted.push_back(v);
    }

    Matrix basis(h, accepted.size());
    for (std::size_t j = 0; j < accepted.size(); ++j) {
        for (std::size_t i = 0; i < h; ++i) basis(i, j) = accepted[j][i];
    }
    return basis;
}

} // namespace ortho
