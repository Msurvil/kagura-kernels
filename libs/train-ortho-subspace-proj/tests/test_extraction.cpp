#include "train_ortho/ortho_subspace.hpp"

#include <cassert>
#include <cmath>
#include <vector>

using train_ortho::ExtractionOptions;
using train_ortho::Matrix;

int main() {
    Matrix positive(5, 3);
    Matrix negative(5, 3);
    const double positive_rows[5][3] = {
        {4.0, 0.0, 0.0}, {0.0, 2.0, 0.0}, {4.0, 0.0, 0.0}, {0.0, -2.0, 0.0}, {0.0, 0.0, 0.0}};
    const double negative_rows[5][3] = {
        {-2.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {-2.0, 0.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, 0.0}};
    for (std::size_t row = 0; row < 5; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            positive(row, column) = positive_rows[row][column];
            negative(row, column) = negative_rows[row][column];
        }
    }

    ExtractionOptions options;
    options.max_rank = 2;
    options.max_iterations = 512;
    options.tolerance = 1.0e-12;
    const auto result = train_ortho::extract_contrastive_subspace(positive, negative, options);
    assert(result.mean_difference.size() == 3);
    assert(std::abs(result.mean_difference[0] - 2.4) < 1.0e-12);
    assert(std::abs(result.mean_difference[1]) < 1.0e-12);
    assert(result.basis.rows() == 3);
    assert(result.basis.cols() == 2);
    assert(result.singular_values.size() == 2);
    assert(train_ortho::orthonormality_error(result.basis) <= 1.0e-9);
    assert(result.singular_values[0] >= result.singular_values[1]);
    assert(result.total_variance > 0.0);
    assert(result.singular_values[0] * result.singular_values[0] <= result.total_variance + 1.0e-9);

    options.max_rank = 2;
    options.variance_threshold = 0.0;
    const auto no_components = train_ortho::extract_contrastive_subspace(positive, negative, options);
    assert(no_components.basis.cols() == 0);
    options.variance_threshold = 0.5;
    const auto incremental = train_ortho::extract_contrastive_subspace(positive, negative, options);
    assert(incremental.basis.cols() >= 1 && incremental.basis.cols() <= 2);
    return 0;
}
