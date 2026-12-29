#include "rank_dp/spectrum.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace rank_dp {
namespace {

void check_scale(double scale) {
    if (!std::isfinite(scale) || scale < 0) {
        throw std::invalid_argument("error scale must be finite and nonnegative");
    }
}

// Column-major scratch matrices. All temporary shapes fit inside the
// validated input's element count.
struct Matrix {
    std::size_t rows, cols;
    std::vector<double> data;

    Matrix(std::size_t m, std::size_t n) : rows(m), cols(n), data(m * n) {}
    double* operator[](std::size_t j) { return data.data() + rows * j; }
    const double* operator[](std::size_t j) const { return data.data() + rows * j; }
};

double dot(const double* x, const double* y, std::size_t n) {
    return std::inner_product(x, x + n, y, 0.0);
}

void accumulate(double* target, const double* x, std::size_t n, double factor) {
    for (std::size_t i = 0; i < n; ++i) {
        target[i] += factor * x[i];
    }
}

// Rotate pairs of columns until their inner products vanish. This works
// directly on the residual, avoiding the condition number of a Gram matrix.
std::vector<double> singular_values(Matrix& a) {
    constexpr double tolerance = 16 * std::numeric_limits<double>::epsilon();
    for (int sweep = 0; sweep < 100; ++sweep) {
        bool changed = false;
        for (std::size_t p = 0; p < a.cols; ++p) {
            for (std::size_t q = p + 1; q < a.cols; ++q) {
                auto* x = a[p];
                auto* y = a[q];
                const double xx = dot(x, x, a.rows);
                const double yy = dot(y, y, a.rows);
                const double xy = dot(x, y, a.rows);
                if (xx == 0 || yy == 0 ||
                    std::abs(xy) <= tolerance * std::sqrt(xx) * std::sqrt(yy)) {
                    continue;
                }
                const double half = 0.5 * (yy - xx);
                const double t = xy / (half + std::copysign(std::hypot(half, xy), half));
                const double c = 1 / std::sqrt(1 + t * t);
                const double s = c * t;
                for (std::size_t i = 0; i < a.rows; ++i) {
                    const double xi = x[i], yi = y[i];
                    x[i] = c * xi - s * yi;
                    y[i] = s * xi + c * yi;
                }
                changed = true;
            }
        }
        if (!changed) {
            std::vector<double> values(a.cols);
            for (std::size_t j = 0; j < a.cols; ++j) {
                values[j] = std::sqrt(dot(a[j], a[j], a.rows));
            }
            std::sort(values.begin(), values.end(), std::greater<>{});
            return values;
        }
    }
    throw std::runtime_error("Jacobi SVD did not converge in 100 sweeps");
}

// Two passes keep the basis orthogonal even when the residual is nearly
// rank deficient. Compact away dependent columns as they appear.
void orthonormalize(Matrix& basis) {
    std::size_t kept = 0;
    for (std::size_t j = 0; j < basis.cols; ++j) {
        auto* v = basis[j];
        const double initial = std::sqrt(dot(v, v, basis.rows));
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t k = 0; k < kept; ++k) {
                accumulate(v, basis[k], basis.rows, -dot(v, basis[k], basis.rows));
            }
        }
        const double norm = std::sqrt(dot(v, v, basis.rows));
        if (norm > 64 * std::numeric_limits<double>::epsilon() * initial) {
            auto* dest = basis[kept++];
            for (std::size_t i = 0; i < basis.rows; ++i) {
                dest[i] = v[i] / norm;
            }
        }
    }
    basis.cols = kept;
}

Matrix range(const Matrix& a, const Matrix& sketch) {
    Matrix q(a.rows, sketch.cols);
    for (std::size_t k = 0; k < sketch.cols; ++k) {
        for (std::size_t j = 0; j < a.cols; ++j) {
            accumulate(q[k], a[j], a.rows, sketch[k][j]);
        }
    }
    orthonormalize(q);
    return q;
}

Matrix transpose_product(const Matrix& a, const Matrix& q) {
    Matrix b(a.cols, q.cols);
    for (std::size_t k = 0; k < q.cols; ++k) {
        for (std::size_t j = 0; j < a.cols; ++j) {
            b[k][j] = dot(a[j], q[k], a.rows);
        }
    }
    return b;
}

// Return the energy missed by the sketch and replace A by (Q^T A)^T.
double project(Matrix& a, RandomizedSvd options) {
    constexpr auto max_rank = ranks.back();
    if (a.cols <= max_rank || options.oversampling >= a.cols - max_rank) {
        return 0;
    }
    std::mt19937_64 random(options.seed);
    Matrix sketch(a.cols, max_rank + options.oversampling);
    for (double& value : sketch.data) {
        value = static_cast<double>(random() >> 11) * 0x1p-52 - 1;
    }
    Matrix q = range(a, sketch);
    for (std::size_t i = 0; i < options.power_iterations && q.cols; ++i) {
        auto right = transpose_product(a, q);
        orthonormalize(right);
        q = range(a, right);
    }
    auto b = transpose_product(a, q);
    // Compute the remainder directly. Subtracting two squared norms would
    // lose the tail of a matrix very close to rank 64.
    double missed = 0;
    for (std::size_t j = 0; j < a.cols; ++j) {
        for (std::size_t k = 0; k < q.cols; ++k) {
            accumulate(a[j], q[k], a.rows, -b[k][j]);
        }
        missed += dot(a[j], a[j], a.rows);
    }
    a = std::move(b);
    return missed;
}

Errors from_matrix(std::span<const double> data, std::size_t rows, std::size_t cols,
                   double scale, const RandomizedSvd* options) {
    check_scale(scale);
    if (!rows || !cols || rows > std::numeric_limits<std::size_t>::max() / cols ||
        rows * cols != data.size()) {
        throw std::invalid_argument("invalid residual shape");
    }
    double peak = 0;
    for (double x : data) {
        if (!std::isfinite(x)) {
            throw std::invalid_argument("nonfinite matrix entry");
        }
        peak = std::max(peak, std::abs(x));
    }
    if (peak == 0 || scale == 0) {
        return {};
    }
    // Work on the taller orientation and keep intermediate dot products bounded.
    Matrix a(std::max(rows, cols), std::min(rows, cols));
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            (rows >= cols ? a[j][i] : a[i][j]) = data[i * cols + j] / peak;
        }
    }
    const double missed = options ? project(a, *options) : 0;
    auto errors = tail_errors(singular_values(a));
    const double factor = peak * std::sqrt(scale);
    for (double& error : errors) {
        error = (error + missed) * factor * factor;
    }
    if (!std::isfinite(errors.front())) {
        throw std::overflow_error("matrix tail energy overflow");
    }
    return errors;
}

} // namespace

Errors tail_errors(std::span<const double> values, double scale) {
    check_scale(scale);
    Errors result{};
    double tail = 0;
    std::size_t j = values.size();
    for (std::size_t k = ranks.size(); k-- > 0;) {
        while (j > ranks[k]) {
            const double x = values[--j];
            if (!std::isfinite(x) || x < 0 || (j + 1 < values.size() && x < values[j + 1])) {
                throw std::invalid_argument("expected descending nonnegative finite singular values");
            }
            tail += scale * x * x;
        }
        result[k] = tail;
    }
    if (!std::isfinite(tail)) {
        throw std::overflow_error("singular value tail energy overflow");
    }
    return result;
}

Errors exact_svd_errors(std::span<const double> data, std::size_t rows,
                        std::size_t cols, double scale) {
    return from_matrix(data, rows, cols, scale, nullptr);
}

Errors randomized_svd_errors(std::span<const double> data, std::size_t rows,
                             std::size_t cols, RandomizedSvd options, double scale) {
    return from_matrix(data, rows, cols, scale, &options);
}

} // namespace rank_dp
