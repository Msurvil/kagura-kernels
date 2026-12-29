#include "train_ortho/ortho_subspace.hpp"

#include <cassert>
#include <stdexcept>

int main() {
    train_ortho::Matrix positive(2, 2, 3.0);
    train_ortho::Matrix negative(2, 2, 3.0);
    train_ortho::ExtractionOptions options;
    options.max_rank = 5;
    const auto zero = train_ortho::extract_contrastive_subspace(positive, negative, options);
    assert(zero.basis.rows() == 2 && zero.basis.cols() == 0);
    assert(zero.singular_values.empty());
    assert(zero.total_variance == 0.0);

    bool thrown = false;
    try {
        train_ortho::Matrix wrong(1, 3);
        (void)train_ortho::extract_contrastive_subspace(positive, wrong);
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    assert(thrown);
    thrown = false;
    try {
        options.variance_threshold = 1.1;
        (void)train_ortho::extract_contrastive_subspace(positive, negative, options);
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    assert(thrown);

    train_ortho::Matrix empty_basis(2, 0);
    train_ortho::Matrix weights(3, 2, 4.0);
    const auto unchanged = train_ortho::project_columns(weights, empty_basis);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        assert(unchanged.data()[i] == weights.data()[i]);
    }
    return 0;
}
