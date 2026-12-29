#include "train_ortho/ortho_subspace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

#if defined(TRAIN_ORTHO_HAS_AVX2)
#include <immintrin.h>
#endif

namespace train_ortho {
namespace {

void require_same_columns(const Matrix& left, const Matrix& right, const char* message) {
    if (left.cols() != right.cols()) {
        throw std::invalid_argument(message);
    }
}

void require_projection_shapes(const Matrix& w, const Matrix& u, bool columns) {
    const std::size_t expected = columns ? w.cols() : w.rows();
    if (u.rows() != expected) {
        throw std::invalid_argument("projection basis has an incompatible row count");
    }
    if (u.cols() == 0) {
        return;
    }
    for (std::size_t i = 0; i < u.size(); ++i) {
        if (!std::isfinite(u.data()[i])) {
            throw std::invalid_argument("projection basis contains a non-finite value");
        }
    }
}

double vector_norm(const std::vector<double>& value) noexcept {
    long double sum = 0.0L;
    for (const double entry : value) {
        sum += static_cast<long double>(entry) * static_cast<long double>(entry);
    }
    return std::sqrt(static_cast<double>(sum));
}

void normalize(std::vector<double>& value) {
    const double norm = vector_norm(value);
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        throw std::invalid_argument("cannot normalize a zero or non-finite vector");
    }
    for (double& entry : value) {
        entry /= norm;
    }
}

void orthogonalize(std::vector<double>& value, const std::vector<std::vector<double>>& columns) {
    // Two MGS passes make the deterministic basis stable even when eigenvalues are close.
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& column : columns) {
            long double dot = 0.0L;
            for (std::size_t i = 0; i < value.size(); ++i) {
                dot += static_cast<long double>(value[i]) * static_cast<long double>(column[i]);
            }
            const double coefficient = static_cast<double>(dot);
            for (std::size_t i = 0; i < value.size(); ++i) {
                value[i] -= coefficient * column[i];
            }
        }
    }
}

void canonicalize_sign(std::vector<double>& value) {
    auto pivot = std::max_element(value.begin(), value.end(), [](double left, double right) {
        return std::abs(left) < std::abs(right);
    });
    if (pivot != value.end() && *pivot < 0.0) {
        for (double& entry : value) {
            entry = -entry;
        }
    }
}

double dot_product(const std::vector<double>& left, const std::vector<double>& right) noexcept {
    long double result = 0.0L;
    for (std::size_t i = 0; i < left.size(); ++i) {
        result += static_cast<long double>(left[i]) * static_cast<long double>(right[i]);
    }
    return static_cast<double>(result);
}

void covariance_apply(
    const std::vector<double>& centered,
    std::size_t sample_count,
    std::size_t dimension,
    double inverse_scale,
    const std::vector<double>& input,
    std::vector<double>& output) {
    std::fill(output.begin(), output.end(), 0.0);
    for (std::size_t sample = 0; sample < sample_count; ++sample) {
        const double* row = centered.data() + sample * dimension;
        long double projection = 0.0L;
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            projection += static_cast<long double>(row[coordinate]) * input[coordinate];
        }
        const double coefficient = static_cast<double>(projection) * inverse_scale;
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            output[coordinate] += coefficient * row[coordinate];
        }
    }
}

void ensure_finite(const Matrix& matrix, const char* message) {
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        if (!std::isfinite(matrix.data()[i])) {
            throw std::invalid_argument(message);
        }
    }
}

double sum_of_squares(const std::vector<double>& value) noexcept {
    long double sum = 0.0L;
    for (const double entry : value) {
        sum += static_cast<long double>(entry) * static_cast<long double>(entry);
    }
    return static_cast<double>(sum);
}

void project_columns_inplace_scalar_impl(Matrix& w, const Matrix& u) {
    require_projection_shapes(w, u, true);
    for (std::size_t row = 0; row < w.rows(); ++row) {
        double* output = w.row_data(row);
        for (std::size_t component = 0; component < u.cols(); ++component) {
            long double coefficient = 0.0L;
            for (std::size_t coordinate = 0; coordinate < w.cols(); ++coordinate) {
                coefficient += static_cast<long double>(output[coordinate]) * u(coordinate, component);
            }
            const double value = static_cast<double>(coefficient);
            for (std::size_t coordinate = 0; coordinate < w.cols(); ++coordinate) {
                output[coordinate] -= value * u(coordinate, component);
            }
        }
    }
}

void project_rows_inplace_scalar_impl(Matrix& w, const Matrix& u) {
    require_projection_shapes(w, u, false);
    for (std::size_t column = 0; column < w.cols(); ++column) {
        for (std::size_t component = 0; component < u.cols(); ++component) {
            long double coefficient = 0.0L;
            for (std::size_t coordinate = 0; coordinate < w.rows(); ++coordinate) {
                coefficient += static_cast<long double>(u(coordinate, component)) * w(coordinate, column);
            }
            const double value = static_cast<double>(coefficient);
            for (std::size_t coordinate = 0; coordinate < w.rows(); ++coordinate) {
                w(coordinate, column) -= u(coordinate, component) * value;
            }
        }
    }
}

#if defined(TRAIN_ORTHO_HAS_AVX2)
double horizontal_sum(__m256d value) noexcept {
    const __m128d low = _mm256_castpd256_pd128(value);
    const __m128d high = _mm256_extractf128_pd(value, 1);
    const __m128d pair = _mm_add_pd(low, high);
    const __m128d shuffled = _mm_shuffle_pd(pair, pair, 1);
    return _mm_cvtsd_f64(_mm_add_sd(pair, shuffled));
}

void project_columns_inplace_avx2_impl(Matrix& w, const Matrix& u) {
    require_projection_shapes(w, u, true);
    for (std::size_t row = 0; row < w.rows(); ++row) {
        double* output = w.row_data(row);
        for (std::size_t component = 0; component < u.cols(); ++component) {
            const double* basis = u.data() + component;
            __m256d accumulator = _mm256_setzero_pd();
            std::size_t coordinate = 0;
            for (; coordinate + 4 <= w.cols(); coordinate += 4) {
                const __m256d left = _mm256_loadu_pd(output + coordinate);
                __m256d right = _mm256_set_pd(
                    basis[(coordinate + 3) * u.cols()],
                    basis[(coordinate + 2) * u.cols()],
                    basis[(coordinate + 1) * u.cols()],
                    basis[coordinate * u.cols()]);
                accumulator = _mm256_fmadd_pd(left, right, accumulator);
            }
            double coefficient = horizontal_sum(accumulator);
            for (; coordinate < w.cols(); ++coordinate) {
                coefficient += output[coordinate] * basis[coordinate * u.cols()];
            }
            const __m256d scalar = _mm256_set1_pd(coefficient);
            coordinate = 0;
            for (; coordinate + 4 <= w.cols(); coordinate += 4) {
                const __m256d current = _mm256_loadu_pd(output + coordinate);
                const __m256d basis_values = _mm256_set_pd(
                    basis[(coordinate + 3) * u.cols()],
                    basis[(coordinate + 2) * u.cols()],
                    basis[(coordinate + 1) * u.cols()],
                    basis[coordinate * u.cols()]);
                _mm256_storeu_pd(output + coordinate, _mm256_fnmadd_pd(scalar, basis_values, current));
            }
            for (; coordinate < w.cols(); ++coordinate) {
                output[coordinate] -= coefficient * basis[coordinate * u.cols()];
            }
        }
    }
}

void project_rows_inplace_avx2_impl(Matrix& w, const Matrix& u) {
    require_projection_shapes(w, u, false);
    for (std::size_t column = 0; column < w.cols(); ++column) {
        for (std::size_t component = 0; component < u.cols(); ++component) {
            const double* basis = u.data() + component;
            __m256d accumulator = _mm256_setzero_pd();
            std::size_t coordinate = 0;
            for (; coordinate + 4 <= w.rows(); coordinate += 4) {
                const __m256d values = _mm256_set_pd(
                    w(coordinate + 3, column),
                    w(coordinate + 2, column),
                    w(coordinate + 1, column),
                    w(coordinate, column));
                const __m256d basis_values = _mm256_set_pd(
                    basis[(coordinate + 3) * u.cols()],
                    basis[(coordinate + 2) * u.cols()],
                    basis[(coordinate + 1) * u.cols()],
                    basis[coordinate * u.cols()]);
                accumulator = _mm256_fmadd_pd(values, basis_values, accumulator);
            }
            double coefficient = horizontal_sum(accumulator);
            for (; coordinate < w.rows(); ++coordinate) {
                coefficient += w(coordinate, column) * basis[coordinate * u.cols()];
            }
            for (coordinate = 0; coordinate < w.rows(); ++coordinate) {
                w(coordinate, column) -= coefficient * basis[coordinate * u.cols()];
            }
        }
    }
}
#endif

}  // namespace

Matrix::Matrix(std::size_t rows, std::size_t cols) { resize(rows, cols); }

Matrix::Matrix(std::size_t rows, std::size_t cols, double value) {
    resize(rows, cols);
    fill(value);
}

void Matrix::resize(std::size_t rows, std::size_t cols) {
    if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
        throw std::length_error("matrix dimensions overflow");
    }
    rows_ = rows;
    cols_ = cols;
    values_.assign(rows * cols, 0.0);
}

void Matrix::fill(double value) noexcept { std::fill(values_.begin(), values_.end(), value); }

SubspaceResult extract_contrastive_subspace(
    const Matrix& positive,
    const Matrix& negative,
    const ExtractionOptions& options) {
    require_same_columns(positive, negative, "activation sets must have the same dimension");
    if (positive.rows() == 0 || negative.rows() == 0 || positive.cols() == 0) {
        throw std::invalid_argument("activation sets must be non-empty");
    }
    if (options.variance_threshold < 0.0 || options.variance_threshold > 1.0 ||
        !std::isfinite(options.variance_threshold)) {
        throw std::invalid_argument("variance threshold must be in [0, 1]");
    }
    if (options.max_iterations == 0 || options.tolerance <= 0.0 || !std::isfinite(options.tolerance)) {
        throw std::invalid_argument("iteration count and tolerance must be positive");
    }
    ensure_finite(positive, "positive activations contain a non-finite value");
    ensure_finite(negative, "negative activations contain a non-finite value");

    const std::size_t dimension = positive.cols();
    const std::size_t sample_count = positive.rows() + negative.rows();
    std::vector<double> positive_mean(dimension, 0.0);
    std::vector<double> negative_mean(dimension, 0.0);
    for (std::size_t row = 0; row < positive.rows(); ++row) {
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            positive_mean[coordinate] += positive(row, coordinate);
        }
    }
    for (std::size_t row = 0; row < negative.rows(); ++row) {
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            negative_mean[coordinate] += negative(row, coordinate);
        }
    }
    for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
        positive_mean[coordinate] /= static_cast<double>(positive.rows());
        negative_mean[coordinate] /= static_cast<double>(negative.rows());
    }

    std::vector<double> centered(sample_count * dimension, 0.0);
    for (std::size_t row = 0; row < positive.rows(); ++row) {
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            centered[row * dimension + coordinate] = positive(row, coordinate) - positive_mean[coordinate];
        }
    }
    for (std::size_t row = 0; row < negative.rows(); ++row) {
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            centered[(positive.rows() + row) * dimension + coordinate] =
                negative(row, coordinate) - negative_mean[coordinate];
        }
    }

    const double inverse_scale = 1.0 / static_cast<double>(std::max<std::size_t>(sample_count, 1));
    const double total_variance = sum_of_squares(centered) * inverse_scale;
    const std::size_t available_rank = std::min(dimension, sample_count);
    const std::size_t requested_rank = options.max_rank == 0
        ? available_rank
        : std::min(options.max_rank, available_rank);

    SubspaceResult result;
    result.mean_difference.resize(dimension);
    for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
        result.mean_difference[coordinate] = positive_mean[coordinate] - negative_mean[coordinate];
    }
    result.total_variance = total_variance;
    result.basis = Matrix(dimension, 0);
    if (requested_rank == 0 || total_variance == 0.0 || options.variance_threshold == 0.0) {
        return result;
    }

    std::vector<std::vector<double>> columns;
    columns.reserve(requested_rank);
    std::vector<double> singular_values;
    singular_values.reserve(requested_rank);
    std::vector<double> vector(dimension);
    std::vector<double> next(dimension);
    double explained = 0.0;
    for (std::size_t component = 0; component < requested_rank; ++component) {
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            const double x = static_cast<double>((coordinate + 1) * (component + 1));
            vector[coordinate] = std::sin(0.7548776662466927 * x) +
                0.1732050807568877 * std::cos(0.5698402909980532 * (x + 1.0));
        }
        orthogonalize(vector, columns);
        const double initial_norm = vector_norm(vector);
        if (!(initial_norm > std::numeric_limits<double>::min())) {
            break;
        }
        for (double& entry : vector) {
            entry /= initial_norm;
        }

        for (std::size_t iteration = 0; iteration < options.max_iterations; ++iteration) {
            covariance_apply(centered, sample_count, dimension, inverse_scale, vector, next);
            orthogonalize(next, columns);
            const double next_norm = vector_norm(next);
            if (!(next_norm > std::numeric_limits<double>::min())) {
                break;
            }
            for (double& entry : next) {
                entry /= next_norm;
            }
            if (dot_product(vector, next) < 0.0) {
                for (double& entry : next) {
                    entry = -entry;
                }
            }
            long double distance_squared = 0.0L;
            for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
                const double difference = next[coordinate] - vector[coordinate];
                distance_squared += static_cast<long double>(difference) * difference;
            }
            vector.swap(next);
            if (std::sqrt(static_cast<double>(distance_squared)) <= options.tolerance) {
                break;
            }
        }

        covariance_apply(centered, sample_count, dimension, inverse_scale, vector, next);
        const double eigenvalue = dot_product(vector, next);
        if (!(eigenvalue > 0.0) || !std::isfinite(eigenvalue)) {
            break;
        }
        canonicalize_sign(vector);
        orthogonalize(vector, columns);
        normalize(vector);
        columns.push_back(vector);
        const double sigma = std::sqrt(std::max(0.0, eigenvalue));
        singular_values.push_back(sigma);
        explained += eigenvalue;
        if (total_variance > 0.0 && explained / total_variance >= options.variance_threshold) {
            break;
        }
    }

    result.basis = Matrix(dimension, columns.size());
    for (std::size_t component = 0; component < columns.size(); ++component) {
        for (std::size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            result.basis(coordinate, component) = columns[component][coordinate];
        }
    }
    result.singular_values = std::move(singular_values);
    return result;
}

SubspaceResult extract_contrastive_subspace(
    const Matrix& positive,
    const Matrix& negative,
    std::size_t rank,
    double variance_threshold) {
    ExtractionOptions options;
    options.max_rank = rank;
    options.variance_threshold = variance_threshold;
    return extract_contrastive_subspace(positive, negative, options);
}

Matrix project_columns_scalar(const Matrix& w, const Matrix& u) {
    require_projection_shapes(w, u, true);
    Matrix output = w;
    std::vector<double> coefficients(u.cols(), 0.0);
    for (std::size_t row = 0; row < output.rows(); ++row) {
        double* values = output.row_data(row);
        for (std::size_t component = 0; component < u.cols(); ++component) {
            long double coefficient = 0.0L;
            for (std::size_t coordinate = 0; coordinate < output.cols(); ++coordinate) {
                coefficient += static_cast<long double>(values[coordinate]) * u(coordinate, component);
            }
            coefficients[component] = static_cast<double>(coefficient);
        }
        for (std::size_t coordinate = 0; coordinate < output.cols(); ++coordinate) {
            long double correction = 0.0L;
            for (std::size_t component = 0; component < u.cols(); ++component) {
                correction += static_cast<long double>(coefficients[component]) * u(coordinate, component);
            }
            values[coordinate] -= static_cast<double>(correction);
        }
    }
    return output;
}

Matrix project_rows_scalar(const Matrix& w, const Matrix& u) {
    require_projection_shapes(w, u, false);
    Matrix output = w;
    std::vector<double> coefficients(u.cols(), 0.0);
    for (std::size_t column = 0; column < output.cols(); ++column) {
        for (std::size_t component = 0; component < u.cols(); ++component) {
            long double coefficient = 0.0L;
            for (std::size_t coordinate = 0; coordinate < output.rows(); ++coordinate) {
                coefficient += static_cast<long double>(u(coordinate, component)) * output(coordinate, column);
            }
            coefficients[component] = static_cast<double>(coefficient);
        }
        for (std::size_t coordinate = 0; coordinate < output.rows(); ++coordinate) {
            long double correction = 0.0L;
            for (std::size_t component = 0; component < u.cols(); ++component) {
                correction += static_cast<long double>(u(coordinate, component)) * coefficients[component];
            }
            output(coordinate, column) -= static_cast<double>(correction);
        }
    }
    return output;
}

void project_columns_inplace_scalar(Matrix& w, const Matrix& u) { project_columns_inplace_scalar_impl(w, u); }

void project_rows_inplace_scalar(Matrix& w, const Matrix& u) { project_rows_inplace_scalar_impl(w, u); }

Matrix project_columns_avx2(const Matrix& w, const Matrix& u) {
    require_projection_shapes(w, u, true);
    Matrix output = w;
    project_columns_inplace_avx2(output, u);
    return output;
}

Matrix project_rows_avx2(const Matrix& w, const Matrix& u) {
    require_projection_shapes(w, u, false);
    Matrix output = w;
    project_rows_inplace_avx2(output, u);
    return output;
}

void project_columns_inplace_avx2(Matrix& w, const Matrix& u) {
#if defined(TRAIN_ORTHO_HAS_AVX2)
    project_columns_inplace_avx2_impl(w, u);
#else
    project_columns_inplace_scalar_impl(w, u);
#endif
}

void project_rows_inplace_avx2(Matrix& w, const Matrix& u) {
#if defined(TRAIN_ORTHO_HAS_AVX2)
    project_rows_inplace_avx2_impl(w, u);
#else
    project_rows_inplace_scalar_impl(w, u);
#endif
}

void project_columns_inplace(Matrix& w, const Matrix& u) { project_columns_inplace_avx2(w, u); }

void project_rows_inplace(Matrix& w, const Matrix& u) { project_rows_inplace_avx2(w, u); }

Matrix project_columns(const Matrix& w, const Matrix& u) { return project_columns_avx2(w, u); }

Matrix project_rows(const Matrix& w, const Matrix& u) { return project_rows_avx2(w, u); }

std::string serialize_basis(const Matrix& basis) {
    ensure_finite(basis, "cannot serialize a non-finite basis");
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << "train_ortho_basis_v1 " << basis.rows() << ' ' << basis.cols() << '\n';
    stream << std::setprecision(17);
    for (std::size_t row = 0; row < basis.rows(); ++row) {
        for (std::size_t column = 0; column < basis.cols(); ++column) {
            if (column != 0) {
                stream << ' ';
            }
            stream << basis(row, column);
        }
        stream << '\n';
    }
    return stream.str();
}

Matrix deserialize_basis(std::string_view serialized) {
    std::istringstream stream{std::string(serialized)};
    stream.imbue(std::locale::classic());
    std::string magic;
    std::size_t rows = 0;
    std::size_t columns = 0;
    if (!(stream >> magic >> rows >> columns) || magic != "train_ortho_basis_v1") {
        throw std::invalid_argument("invalid basis serialization header");
    }
    Matrix basis(rows, columns);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            if (!(stream >> basis(row, column)) || !std::isfinite(basis(row, column))) {
                throw std::invalid_argument("invalid basis serialization value");
            }
        }
    }
    std::string extra;
    if (stream >> extra) {
        throw std::invalid_argument("extra data after basis serialization");
    }
    return basis;
}

double frobenius_norm(const Matrix& matrix) noexcept {
    long double sum = 0.0L;
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        const long double value = matrix.data()[i];
        sum += value * value;
    }
    return std::sqrt(static_cast<double>(sum));
}

double orthonormality_error(const Matrix& basis) noexcept {
    long double sum = 0.0L;
    for (std::size_t left = 0; left < basis.cols(); ++left) {
        for (std::size_t right = 0; right < basis.cols(); ++right) {
            long double product = 0.0L;
            for (std::size_t row = 0; row < basis.rows(); ++row) {
                product += static_cast<long double>(basis(row, left)) * basis(row, right);
            }
            if (left == right) {
                product -= 1.0L;
            }
            sum += product * product;
        }
    }
    return std::sqrt(static_cast<double>(sum));
}

double projection_idempotence_error(const Matrix& basis) {
    const std::size_t dimension = basis.rows();
    Matrix projection(dimension, dimension, 0.0);
    for (std::size_t row = 0; row < dimension; ++row) {
        for (std::size_t column = 0; column < dimension; ++column) {
            double value = row == column ? 1.0 : 0.0;
            for (std::size_t component = 0; component < basis.cols(); ++component) {
                value -= basis(row, component) * basis(column, component);
            }
            projection(row, column) = value;
        }
    }
    Matrix square(dimension, dimension, 0.0);
    for (std::size_t row = 0; row < dimension; ++row) {
        for (std::size_t middle = 0; middle < dimension; ++middle) {
            const double left = projection(row, middle);
            for (std::size_t column = 0; column < dimension; ++column) {
                square(row, column) += left * projection(middle, column);
            }
        }
    }
    for (std::size_t i = 0; i < square.size(); ++i) {
        square.data()[i] -= projection.data()[i];
    }
    return frobenius_norm(square);
}

double nullspace_error(const Matrix& weights, const Matrix& basis) {
    Matrix projected = project_columns_scalar(weights, basis);
    long double sum = 0.0L;
    for (std::size_t row = 0; row < projected.rows(); ++row) {
        for (std::size_t component = 0; component < basis.cols(); ++component) {
            long double value = 0.0L;
            for (std::size_t coordinate = 0; coordinate < projected.cols(); ++coordinate) {
                value += static_cast<long double>(projected(row, coordinate)) * basis(coordinate, component);
            }
            sum += value * value;
        }
    }
    return std::sqrt(static_cast<double>(sum));
}

double orthogonal_preservation_error(
    const Matrix& weights,
    const Matrix& basis,
    const std::vector<double>& vector) {
    require_projection_shapes(weights, basis, true);
    if (vector.size() != weights.cols()) {
        throw std::invalid_argument("test vector has an incompatible dimension");
    }
    Matrix projected = project_columns_scalar(weights, basis);
    long double sum = 0.0L;
    for (std::size_t row = 0; row < weights.rows(); ++row) {
        long double original = 0.0L;
        long double filtered = 0.0L;
        for (std::size_t coordinate = 0; coordinate < weights.cols(); ++coordinate) {
            original += static_cast<long double>(weights(row, coordinate)) * vector[coordinate];
            filtered += static_cast<long double>(projected(row, coordinate)) * vector[coordinate];
        }
        const long double difference = filtered - original;
        sum += difference * difference;
    }
    return std::sqrt(static_cast<double>(sum));
}

}  // namespace train_ortho
