#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace train_ortho {

/** A compact row-major dense matrix used by the library. */
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols);
    Matrix(std::size_t rows, std::size_t cols, double value);

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
    [[nodiscard]] double* data() noexcept { return values_.data(); }
    [[nodiscard]] const double* data() const noexcept { return values_.data(); }
    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }

    double& operator()(std::size_t row, std::size_t col) noexcept {
        return values_[row * cols_ + col];
    }
    const double& operator()(std::size_t row, std::size_t col) const noexcept {
        return values_[row * cols_ + col];
    }

    double* row_data(std::size_t row) noexcept { return values_.data() + row * cols_; }
    const double* row_data(std::size_t row) const noexcept { return values_.data() + row * cols_; }

    void resize(std::size_t rows, std::size_t cols);
    void fill(double value) noexcept;

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> values_;
};

struct ExtractionOptions {
    // Zero means the largest rank supported by the centered samples.
    std::size_t max_rank = 0;
    // Stop after the cumulative explained variance reaches this value.
    double variance_threshold = 1.0;
    std::size_t max_iterations = 256;
    double tolerance = 1.0e-10;
};

struct SubspaceResult {
    std::vector<double> mean_difference;
    Matrix basis;
    std::vector<double> singular_values;
    double total_variance = 0.0;
};

SubspaceResult extract_contrastive_subspace(
    const Matrix& positive,
    const Matrix& negative,
    const ExtractionOptions& options = {});

SubspaceResult extract_contrastive_subspace(
    const Matrix& positive,
    const Matrix& negative,
    std::size_t rank,
    double variance_threshold = 1.0);

// The returned matrix has the same shape as W. U must have U.rows() == W.cols().
Matrix project_columns(const Matrix& w, const Matrix& u);
Matrix project_columns_scalar(const Matrix& w, const Matrix& u);
Matrix project_columns_avx2(const Matrix& w, const Matrix& u);
void project_columns_inplace(Matrix& w, const Matrix& u);
void project_columns_inplace_scalar(Matrix& w, const Matrix& u);
void project_columns_inplace_avx2(Matrix& w, const Matrix& u);

// Row-space projection. W is interpreted as [U.rows(), n].
Matrix project_rows(const Matrix& w, const Matrix& u);
Matrix project_rows_scalar(const Matrix& w, const Matrix& u);
Matrix project_rows_avx2(const Matrix& w, const Matrix& u);
void project_rows_inplace(Matrix& w, const Matrix& u);
void project_rows_inplace_scalar(Matrix& w, const Matrix& u);
void project_rows_inplace_avx2(Matrix& w, const Matrix& u);

std::string serialize_basis(const Matrix& basis);
Matrix deserialize_basis(std::string_view serialized);

double frobenius_norm(const Matrix& matrix) noexcept;
double orthonormality_error(const Matrix& basis) noexcept;
double projection_idempotence_error(const Matrix& basis);
double nullspace_error(const Matrix& weights, const Matrix& basis);
double orthogonal_preservation_error(
    const Matrix& weights,
    const Matrix& basis,
    const std::vector<double>& vector);

}  // namespace train_ortho
