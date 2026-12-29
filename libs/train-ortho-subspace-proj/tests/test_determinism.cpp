#include "train_ortho/ortho_subspace.hpp"

#include <cassert>

int main() {
    train_ortho::Matrix positive(6, 5);
    train_ortho::Matrix negative(4, 5);
    for (std::size_t row = 0; row < positive.rows(); ++row) {
        for (std::size_t column = 0; column < positive.cols(); ++column) {
            positive(row, column) = static_cast<double>((row + 1) * (column + 2)) * 0.17;
        }
    }
    for (std::size_t row = 0; row < negative.rows(); ++row) {
        for (std::size_t column = 0; column < negative.cols(); ++column) {
            negative(row, column) = static_cast<double>((row + 3) * (column + 1)) * -0.11;
        }
    }
    train_ortho::ExtractionOptions options;
    options.max_rank = 3;
    options.max_iterations = 300;
    const auto first = train_ortho::extract_contrastive_subspace(positive, negative, options);
    const auto second = train_ortho::extract_contrastive_subspace(positive, negative, options);
    assert(train_ortho::serialize_basis(first.basis) == train_ortho::serialize_basis(second.basis));
    assert(first.mean_difference == second.mean_difference);
    assert(first.singular_values == second.singular_values);
    return 0;
}
