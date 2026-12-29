#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ortho {
namespace {

using detail::Kernels;

// Energy = sum * scale^2. Keep the usual dot-product path for normal values.
struct Energy {
    double sum, scale;

    double ratio_to(Energy original) const {
        if (original.sum == 0) return 1;
        if (sum == 0) return 0;
        if (scale == original.scale) return sum / original.sum;
        const double ratio = (scale / original.scale) * (std::sqrt(sum) / std::sqrt(original.sum));
        return ratio * ratio;
    }

    double norm() const { return scale * std::sqrt(sum); }
};

Energy energy(const Matrix& matrix, Kernels ops) {
    if (matrix.data().empty()) return {0, 1};
    double sum = 0;
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        sum += ops.dot(matrix.row(i), matrix.row(i));
    }
    if (std::isnormal(sum)) return {sum, 1};

    // Recover from overflow or underflow in the squares, including all-zero sums.
    detail::check_finite(matrix);
    double scale = 0;
    for (double value : matrix.data()) scale = std::max(scale, std::abs(value));
    if (scale == 0) return {0, 1};
    sum = 0;
    for (double value : matrix.data()) {
        const double normalized = value / scale;
        sum += normalized * normalized;
    }
    return {sum, scale};
}

// Both projections use the compact row-major transpose for the Gram check.
Matrix checked_transpose(const Matrix& u, std::size_t dimension, Kernels ops) {
    if (!dimension || u.rows() != dimension || u.cols() > dimension) {
        throw std::invalid_argument("basis shape does not match projection axis");
    }
    Matrix ut(u.cols(), dimension);
    for (std::size_t j = 0; j < u.cols(); ++j) {
        for (std::size_t i = 0; i < dimension; ++i) ut(j, i) = u(i, j);
    }
    double error2 = 0;
    for (std::size_t i = 0; i < ut.rows(); ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const double error = ops.dot(ut.row(i), ut.row(j)) - (i == j ? 1.0 : 0.0);
            error2 += (i == j ? 1.0 : 2.0) * error * error;
        }
    }
    if (!(error2 <= 1e-20)) throw std::invalid_argument("basis must have orthonormal columns");
    return ut;
}

Matrix negative_wu(const Matrix& w, const Matrix& ut, Kernels ops) {
    Matrix result(w.rows(), ut.rows());
    for (std::size_t i = 0; i < w.rows(); ++i) {
        for (std::size_t j = 0; j < ut.rows(); ++j) {
            result(i, j) = -ops.dot(w.row(i), ut.row(j));
        }
    }
    return result;
}

Matrix utw(const Matrix& w, const Matrix& negative_u, Kernels ops) {
    Matrix result(negative_u.cols(), w.cols());
    for (std::size_t i = 0; i < w.rows(); ++i) {
        for (std::size_t j = 0; j < negative_u.cols(); ++j) {
            ops.axpy(result.row(j), w.row(i), -negative_u(i, j));
        }
    }
    return result;
}

LoRA factors(const Matrix& w, const Matrix& u, Side side, Kernels ops) {
    if (!w.rows() || !w.cols()) throw std::invalid_argument("empty weight matrix");
    Matrix ut = checked_transpose(u, side == Side::Right ? w.cols() : w.rows(), ops);
    if (side == Side::Right) return {negative_wu(w, ut, ops), std::move(ut)};
    Matrix a = u;
    for (double& x : a.data()) x = -x;
    Matrix b = utw(w, a, ops);
    return {std::move(a), std::move(b)};
}

void add_delta(Matrix& w, const LoRA& delta, double scale, Kernels ops) {
    for (std::size_t i = 0; i < w.rows(); ++i) {
        for (std::size_t j = 0; j < delta.B.rows(); ++j) {
            ops.axpy(w.row(i), delta.B.row(j), scale * delta.A(i, j));
        }
    }
}

Metrics apply_projection(Matrix& weights, const LoRA& delta, Side side, Kernels ops) {
    const auto before = energy(weights, ops);
    detail::check_finite(side == Side::Right ? delta.A : delta.B);
    add_delta(weights, delta, 1.0, ops);
    const auto after = energy(weights, ops);
    // Measure the actual residual after rounding, independently of the energy identity.
    const Matrix residual = side == Side::Right ? negative_wu(weights, delta.B, ops)
                                                : utw(weights, delta.A, ops);
    return {after.ratio_to(before), energy(residual, ops).norm()};
}

} // namespace

LoRA export_lora(const Matrix& weights, const Matrix& basis, Side side, Backend backend) {
    detail::check_finite(weights);
    LoRA delta = factors(weights, basis, side, detail::kernels(backend));
    detail::check_finite(delta.A);
    detail::check_finite(delta.B);
    return delta;
}

Matrix apply_lora(const Matrix& weights, const LoRA& adapter, Backend backend, double scale) {
    if (!weights.rows() || !weights.cols() || weights.rows() != adapter.A.rows() ||
        adapter.A.cols() != adapter.B.rows() || adapter.B.cols() != weights.cols() ||
        !std::isfinite(scale)) {
        throw std::invalid_argument("incompatible adapter dimensions or scale");
    }
    detail::check_finite(adapter.A);
    detail::check_finite(adapter.B);
    Matrix result = weights;
    add_delta(result, adapter, scale, detail::kernels(backend));
    detail::check_finite(result);
    return result;
}

Metrics project_in_place(Matrix& weights, const Matrix& basis, Side side, Backend backend) {
    const auto ops = detail::kernels(backend);
    return apply_projection(weights, factors(weights, basis, side, ops), side, ops);
}

Projection project(const Matrix& weights, const Matrix& basis, Side side, Backend backend) {
    const auto ops = detail::kernels(backend);
    auto delta = factors(weights, basis, side, ops);
    Matrix result = weights;
    const auto metrics = apply_projection(result, delta, side, ops);
    return {std::move(result), metrics, std::move(delta)};
}

} // namespace ortho
