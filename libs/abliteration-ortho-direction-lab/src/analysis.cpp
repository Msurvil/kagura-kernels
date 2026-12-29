#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ortho {
namespace {

using Vector = std::vector<double>;
constexpr double eps = std::numeric_limits<double>::epsilon();

double length(detail::Row v) {
    double norm = 0;
    for (double x : v) norm = std::hypot(norm, x);
    return norm;
}

Vector mean(const Matrix& samples) {
    Vector result(samples.cols());
    for (std::size_t j = 0; j < samples.cols(); ++j) {
        long double sum = 0;
        for (std::size_t i = 0; i < samples.rows(); ++i) sum += samples(i, j);
        result[j] = static_cast<double>(sum / samples.rows());
    }
    return result;
}

double cosine(detail::Row a, detail::Row b) {
    const double na = length(a), nb = length(b);
    if (na == 0 || nb == 0) return na == nb ? 1.0 : 0.0;
    double sum = 0;
    for (std::size_t j = 0; j < a.size(); ++j) sum += (a[j] / na) * (b[j] / nb);
    return std::clamp(sum, -1.0, 1.0);
}

double projected_noise_norm(const Matrix& samples, detail::Row center, detail::Row unit) {
    double norm = 0;
    for (std::size_t i = 0; i < samples.rows(); ++i) {
        double score = 0;
        for (std::size_t j = 0; j < samples.cols(); ++j) {
            score += (samples(i, j) - center[j]) * unit[j];
        }
        norm = std::hypot(norm, score);
    }
    return norm;
}

// Cyclic symmetric Jacobi rotations. Rows of vectors are the eigenvectors,
// and the diagonal of gram holds their eigenvalues on return.
Matrix diagonalize(Matrix& gram, double cutoff) {
    const auto n = gram.rows();
    Matrix vectors(n, n);
    for (std::size_t i = 0; i < n; ++i) vectors(i, i) = 1;
    for (int sweep = 0; sweep < 64; ++sweep) {
        bool changed = false;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double off = gram(p, q);
                if (std::abs(off) <= cutoff) continue;
                changed = true;
                const double gap = (gram(q, q) - gram(p, p)) * 0.5;
                const double t = off / (gap + std::copysign(std::hypot(gap, off), gap));
                const double c = 1 / std::hypot(1.0, t), s = t * c;
                gram(p, p) -= t * off;
                gram(q, q) += t * off;
                gram(p, q) = gram(q, p) = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double x = vectors(p, i), y = vectors(q, i);
                    vectors(p, i) = c * x - s * y;
                    vectors(q, i) = s * x + c * y;
                    if (i == p || i == q) continue;
                    const double a = gram(p, i), b = gram(q, i);
                    gram(i, p) = gram(p, i) = c * a - s * b;
                    gram(i, q) = gram(q, i) = s * a + c * b;
                }
            }
        }
        if (!changed) return vectors;
    }
    throw std::runtime_error("covariance eigensolver did not converge");
}

Vector filter(const Matrix& pos, const Matrix& neg, detail::Row mp, detail::Row mn,
              detail::Row diff, const AnalysisOptions& options) {
    const auto n = pos.rows() + neg.rows(), h = pos.cols();
    const bool pca = options.method == Direction::PCA;
    const bool dual = n < h;
    const auto dim = std::min(n, h);
    const auto ops = detail::kernels(Backend::Scalar);
    // PCA uses total covariance. ZCA uses pooled within-class covariance.
    // Store the shorter dimension first to form only the smaller Gram matrix.
    Matrix x(dim, std::max(n, h));
    const auto df = pca ? n - 1 : std::max<std::size_t>(1, n - 2);
    const double scale = 1 / std::sqrt(static_cast<double>(df));
    const double fraction = static_cast<double>(pos.rows()) / static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
        const bool positive = i < pos.rows();
        const auto row = positive ? pos.row(i) : neg.row(i - pos.rows());
        for (std::size_t j = 0; j < h; ++j) {
            const double center = pca ? mn[j] + diff[j] * fraction : (positive ? mp[j] : mn[j]);
            (dual ? x(i, j) : x(j, i)) = (row[j] - center) * scale;
        }
    }
    Matrix gram(dim, dim);
    double largest = 0;
    for (std::size_t i = 0; i < dim; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            gram(i, j) = gram(j, i) = ops.dot(x.row(i), x.row(j));
        }
        largest = std::max(largest, gram(i, i));
    }
    if (!std::isfinite(largest)) throw std::overflow_error("covariance overflow");
    const double cutoff = 8 * eps * largest;
    const Matrix vectors = diagonalize(gram, cutoff);
    std::vector<std::size_t> order(dim);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return gram(a, a) > gram(b, b);
    });

    Vector result(h), remaining(diff.begin(), diff.end()), component(h);
    for (std::size_t index = 0; index < dim; ++index) {
        const auto i = order[index];
        const double lambda = gram(i, i);
        if (lambda <= cutoff * static_cast<double>(dim) || (pca && index >= options.components)) break;
        if (dual) {
            // Convert a sample-space eigenvector v to X^T v / ||X^T v||.
            std::fill(component.begin(), component.end(), 0.0);
            for (std::size_t j = 0; j < n; ++j) ops.axpy(component, x.row(j), vectors(i, j));
            const double norm = length(component);
            if (norm == 0) continue;
            for (double& value : component) value /= norm;
        } else {
            std::copy(vectors.row(i).begin(), vectors.row(i).end(), component.begin());
        }
        const double coefficient = ops.dot(component, diff);
        if (pca) {
            ops.axpy(result, component, coefficient);
        } else {
            ops.axpy(remaining, component, -coefficient);
            ops.axpy(result, component, coefficient / std::sqrt(lambda + options.ridge));
        }
    }
    // Unobserved dimensions have zero variance, not zero signal.
    if (!pca) ops.axpy(result, remaining, 1 / std::sqrt(options.ridge));
    if (pca && length(result) <= 32 * eps * length(diff)) std::fill(result.begin(), result.end(), 0.0);
    return result;
}

} // namespace

LayerAnalysis analyze_layer(const Matrix& positive, const Matrix& negative, const AnalysisOptions& options) {
    if (!positive.rows() || !negative.rows() || !positive.cols() || positive.cols() != negative.cols()) {
        throw std::invalid_argument("expected two nonempty activation matrices with equal width");
    }
    if (!(options.max_mean_cosine >= -1 && options.max_mean_cosine <= 1) ||
        !std::isfinite(options.min_snr) || options.min_snr < 0 ||
        (options.method == Direction::Whitened && (!(options.ridge > 0) || !std::isfinite(options.ridge))) ||
        (options.method == Direction::PCA && !options.components)) {
        throw std::invalid_argument("invalid screening threshold, ridge or PCA component count");
    }
    detail::check_finite(positive);
    detail::check_finite(negative);
    const Vector mp = mean(positive), mn = mean(negative);
    Vector diff(mp.size());
    for (std::size_t j = 0; j < mp.size(); ++j) diff[j] = mp[j] - mn[j];
    const double signal = length(diff), similarity = cosine(mp, mn);
    if (!std::isfinite(signal)) throw std::overflow_error("activation mean difference overflow");
    if (signal == 0) return {diff, diff, similarity, 0, false};

    Vector unit = diff;
    for (double& value : unit) value /= signal;
    const double noise = std::hypot(projected_noise_norm(positive, mp, unit),
                                    projected_noise_norm(negative, mn, unit));
    const auto df = positive.rows() + negative.rows() - 2;
    const double snr = noise == 0 ? std::numeric_limits<double>::infinity()
                                  : signal / (noise / std::sqrt(static_cast<double>(df)));
    Vector direction = options.method == Direction::MeanDiff ? diff :
                       filter(positive, negative, mp, mn, diff, options);
    const double norm = length(direction);
    if (!std::isfinite(norm)) throw std::overflow_error("filtered direction overflow");
    const bool selected = norm > 0 && similarity <= options.max_mean_cosine && snr >= options.min_snr;
    return {std::move(diff), std::move(direction), similarity, snr, selected};
}

} // namespace ortho
