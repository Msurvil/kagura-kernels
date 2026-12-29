#include "train_ortho/ortho_subspace.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>

int main() {
    train_ortho::Matrix basis(3, 2);
    basis(0, 0) = 1.0 / 3.0;
    basis(1, 0) = -2.0 / 3.0;
    basis(2, 0) = 2.0 / 3.0;
    basis(0, 1) = -0.5;
    basis(1, 1) = 0.25;
    basis(2, 1) = 0.75;
    const std::string serialized = train_ortho::serialize_basis(basis);
    const auto restored = train_ortho::deserialize_basis(serialized);
    assert(restored.rows() == basis.rows() && restored.cols() == basis.cols());
    for (std::size_t i = 0; i < basis.size(); ++i) {
        assert(restored.data()[i] == basis.data()[i]);
    }
    assert(serialized == train_ortho::serialize_basis(restored));

    bool thrown = false;
    try {
        (void)train_ortho::deserialize_basis("bad 1 1\n0\n");
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    assert(thrown);
    return 0;
}
