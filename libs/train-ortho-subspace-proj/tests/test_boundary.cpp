#include "train_ortho/ortho_subspace.hpp"

#include <cassert>
#include <cmath>

int main() {
    train_ortho::Matrix positive(3, 1);
    train_ortho::Matrix negative(2, 1);
    positive(0, 0) = 1.0;
    positive(1, 0) = 2.0;
    positive(2, 0) = 4.0;
    negative(0, 0) = -1.0;
    negative(1, 0) = -2.0;
    train_ortho::ExtractionOptions options;
    options.max_rank = 1;
    const auto result = train_ortho::extract_contrastive_subspace(positive, negative, options);
    assert(result.basis.rows() == 1 && result.basis.cols() == 1);
    assert(std::abs(std::abs(result.basis(0, 0)) - 1.0) <= 1.0e-12);

    train_ortho::Matrix one(1, 1);
    one(0, 0) = 7.0;
    train_ortho::Matrix u(1, 1);
    u(0, 0) = 1.0;
    const auto projected = train_ortho::project_columns(one, u);
    assert(std::abs(projected(0, 0)) <= 1.0e-12);
    return 0;
}
