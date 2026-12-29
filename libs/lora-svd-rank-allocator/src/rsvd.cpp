#include "lora_svd/lora_svd.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace lora_svd {
namespace {

void orthogonalize_against(const Matrix& q, std::size_t count, std::vector<double>& v) {
    for (std::size_t pass = 0; pass < 2; ++pass) {
        for (std::size_t j = 0; j < count; ++j) {
            double projection = 0.0;
            for (std::size_t i = 0; i < q.rows(); ++i) projection += q(i, j) * v[i];
            for (std::size_t i = 0; i < q.rows(); ++i) v[i] -= projection * q(i, j);
        }
    }
}

}  // namespace

QRResult modified_gram_schmidt_qr(const Matrix& a) {
    const std::size_t m = a.rows();
    const std::size_t n = a.cols();
    const std::size_t k = std::min(m, n);
    Matrix q(m, k, 0.0);
    Matrix r(k, n, 0.0);
    const double scale = std::max(1.0, std::sqrt(frobenius_norm_squared(a)));
    const double threshold = std::numeric_limits<double>::epsilon() * scale * 32.0;

    for (std::size_t j = 0; j < n; ++j) {
        std::vector<double> v(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) v[i] = a(i, j);
        const std::size_t prior_count = std::min(j, k);
        if (j < k) {
            for (std::size_t pass = 0; pass < 2; ++pass) {
                for (std::size_t prior = 0; prior < prior_count; ++prior) {
                    double projection = 0.0;
                    for (std::size_t i = 0; i < m; ++i) projection += q(i, prior) * v[i];
                    r(prior, j) += projection;
                    for (std::size_t i = 0; i < m; ++i) v[i] -= projection * q(i, prior);
                }
            }
            double norm = 0.0;
            for (double value : v) norm += value * value;
            norm = std::sqrt(norm);
            if (norm <= threshold) {
                // Complete a rank-deficient basis with a coordinate vector so Q remains orthonormal.
                bool found = false;
                for (std::size_t coordinate = 0; coordinate < m && !found; ++coordinate) {
                    std::fill(v.begin(), v.end(), 0.0);
                    v[coordinate] = 1.0;
                    orthogonalize_against(q, j, v);
                    norm = 0.0;
                    for (double value : v) norm += value * value;
                    norm = std::sqrt(norm);
                    if (norm > threshold) found = true;
                }
                if (!found) norm = 1.0;
                r(j, j) = 0.0;
            } else {
                r(j, j) = norm;
            }
            for (std::size_t i = 0; i < m; ++i) q(i, j) = v[i] / norm;
        } else {
            for (std::size_t prior = 0; prior < prior_count; ++prior) {
                double projection = 0.0;
                for (std::size_t i = 0; i < m; ++i) projection += q(i, prior) * v[i];
                r(prior, j) = projection;
            }
        }
    }
    return {std::move(q), std::move(r)};
}


EigenResult symmetric_jacobi_eigen(const Matrix& symmetric, double tolerance, std::size_t max_sweeps) {
    if (symmetric.rows() != symmetric.cols()) throw std::invalid_argument("eigensolver requires a square matrix");
    const std::size_t n = symmetric.rows();
    Matrix a = symmetric;
    Matrix vectors(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) vectors(i, i) = 1.0;
    if (n == 0) return {{}, std::move(vectors)};
    if (max_sweeps == 0) max_sweeps = 50 * n * n + 1;
    for (std::size_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off_diagonal = 0.0;
        std::size_t p = 0;
        std::size_t q = 0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const double value = std::abs(a(i, j));
                if (value > max_off_diagonal) {
                    max_off_diagonal = value;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off_diagonal <= tolerance) break;
        const double app = a(p, p);
        const double aqq = a(q, q);
        const double apq = a(p, q);
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        a(p, p) = app - t * apq;
        a(q, q) = aqq + t * apq;
        a(p, q) = 0.0;
        a(q, p) = 0.0;
        for (std::size_t k = 0; k < n; ++k) {
            if (k == p || k == q) continue;
            const double akp = a(k, p);
            const double akq = a(k, q);
            a(k, p) = c * akp - s * akq;
            a(p, k) = a(k, p);
            a(k, q) = s * akp + c * akq;
            a(q, k) = a(k, q);
        }
        for (std::size_t k = 0; k < n; ++k) {
            const double vkp = vectors(k, p);
            const double vkq = vectors(k, q);
            vectors(k, p) = c * vkp - s * vkq;
            vectors(k, q) = s * vkp + c * vkq;
        }
    }
    std::vector<std::size_t> order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&a](std::size_t lhs, std::size_t rhs) {
        return a(lhs, lhs) > a(rhs, rhs);
    });
    std::vector<double> values(n, 0.0);
    Matrix sorted_vectors(n, n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        values[j] = a(order[j], order[j]);
        for (std::size_t i = 0; i < n; ++i) sorted_vectors(i, j) = vectors(i, order[j]);
    }
    return {std::move(values), std::move(sorted_vectors)};
}

RandomizedSVDResult randomized_svd(const Matrix& a, const RandomizedSVDOptions& options) {
    if (options.rank == 0 || a.rows() == 0 || a.cols() == 0) {
        return {Matrix(a.rows(), 0), {}, Matrix(0, a.cols()), options.rank, 0};
    }
    const std::size_t min_dimension = std::min(a.rows(), a.cols());
    const std::size_t effective_rank = std::min(options.rank, min_dimension);
    const std::size_t requested_core = options.rank > static_cast<std::size_t>(-1) - options.oversample
                                           ? min_dimension
                                           : options.rank + options.oversample;
    const std::size_t core_rank = std::min(min_dimension, requested_core);
    Matrix omega(a.cols(), core_rank, 0.0);
    std::mt19937_64 generator(options.seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (std::size_t i = 0; i < omega.rows(); ++i) {
        for (std::size_t j = 0; j < omega.cols(); ++j) omega(i, j) = normal(generator);
    }

    QRResult initial = modified_gram_schmidt_qr(gemm(a, omega, options.backend));
    Matrix q = std::move(initial.q);
    for (std::size_t iteration = 0; iteration < options.power_iterations; ++iteration) {
        QRResult right = modified_gram_schmidt_qr(gemm_transpose_a(a, q, options.backend));
        QRResult left = modified_gram_schmidt_qr(gemm(a, right.q, options.backend));
        q = std::move(left.q);
    }
    Matrix core = gemm_transpose_a(q, a, options.backend);
    Matrix core_transpose(core.cols(), core.rows(), 0.0);
    for (std::size_t i = 0; i < core.rows(); ++i) {
        for (std::size_t j = 0; j < core.cols(); ++j) core_transpose(j, i) = core(i, j);
    }
    Matrix gram = gemm(core, core_transpose, options.backend);
    for (std::size_t i = 0; i < gram.rows(); ++i) {
        for (std::size_t j = i + 1; j < gram.cols(); ++j) {
            const double average = 0.5 * (gram(i, j) + gram(j, i));
            gram(i, j) = average;
            gram(j, i) = average;
        }
    }
    EigenResult eig = symmetric_jacobi_eigen(gram);
    Matrix u_all = gemm(q, eig.vectors, options.backend);
    Matrix eig_transpose(eig.vectors.cols(), eig.vectors.rows(), 0.0);
    for (std::size_t i = 0; i < eig.vectors.rows(); ++i) {
        for (std::size_t j = 0; j < eig.vectors.cols(); ++j) eig_transpose(j, i) = eig.vectors(i, j);
    }
    Matrix vt_all = gemm(eig_transpose, core, options.backend);
    Matrix u(a.rows(), effective_rank, 0.0);
    Matrix vt(effective_rank, a.cols(), 0.0);
    std::vector<double> singular_values(effective_rank, 0.0);
    for (std::size_t j = 0; j < effective_rank; ++j) {
        const double sigma = std::sqrt(std::max(0.0, eig.values[j]));
        singular_values[j] = sigma;
        for (std::size_t i = 0; i < a.rows(); ++i) u(i, j) = u_all(i, j);
        if (sigma > std::numeric_limits<double>::epsilon()) {
            for (std::size_t column = 0; column < a.cols(); ++column) vt(j, column) = vt_all(j, column) / sigma;
        }
    }
    return {std::move(u), std::move(singular_values), std::move(vt), options.rank, effective_rank};
}

}  // namespace lora_svd
