#include "train_ortho/ortho_subspace.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    train_ortho::Matrix basis(4, 2);
    basis(0, 0) = 1.0;
    basis(1, 0) = 0.0;
    basis(2, 0) = 0.0;
    basis(3, 0) = 0.0;
    basis(0, 1) = 0.0;
    basis(1, 1) = 1.0;
    basis(2, 1) = 0.0;
    basis(3, 1) = 0.0;

    train_ortho::Matrix weights(2, 4);
    for (std::size_t row = 0; row < weights.rows(); ++row) {
        for (std::size_t column = 0; column < weights.cols(); ++column) {
            weights(row, column) = static_cast<double>(1 + row * 4 + column);
        }
    }
    const auto scalar = train_ortho::project_columns_scalar(weights, basis);
    const auto accelerated = train_ortho::project_columns(weights, basis);
    for (std::size_t i = 0; i < scalar.size(); ++i) {
        assert(std::abs(scalar.data()[i] - accelerated.data()[i]) <= 1.0e-12);
    }
    assert(train_ortho::nullspace_error(weights, basis) <= 1.0e-12);
    const std::vector<double> orthogonal_vector{0.0, 0.0, 2.0, -3.0};
    assert(train_ortho::orthogonal_preservation_error(weights, basis, orthogonal_vector) <= 1.0e-12);
    assert(train_ortho::projection_idempotence_error(basis) <= 1.0e-12);

    train_ortho::Matrix row_weights(4, 2);
    for (std::size_t row = 0; row < row_weights.rows(); ++row) {
        row_weights(row, 0) = static_cast<double>(row + 1);
        row_weights(row, 1) = static_cast<double>(10 + row);
    }
    const auto row_projected = train_ortho::project_rows(row_weights, basis);
    assert(std::abs(row_projected(0, 0)) <= 1.0e-12);
    assert(std::abs(row_projected(1, 1)) <= 1.0e-12);
    return 0;
}
