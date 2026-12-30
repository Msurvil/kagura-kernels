#include "check.hpp"

#include <iterator>

int main() {
    using ir::DType;
    using ir::TensorType;
    constexpr DType types[]{DType::i8, DType::i32, DType::i64, DType::f16, DType::f32, DType::f64};
    constexpr ir::Dim widths[]{1, 4, 8, 2, 4, 8};
    for (std::size_t i = 0; i < std::size(types); ++i) {
        const TensorType scalar{types[i]};
        CHECK(scalar.shape().empty());
        CHECK(scalar.dtype() == types[i]);
        CHECK(scalar.elements() == 1);
        CHECK(scalar.bytes() == widths[i]);
        const TensorType cube{types[i], {2, 3, 4}};
        CHECK(cube.elements() == 24);
        CHECK(cube.bytes() == 24 * widths[i]);
        CHECK(cube != TensorType{types[i], {2, 4, 3}});
        CHECK(TensorType(types[i], {2, 0, 4}).bytes() == 0);
    }
    ir::Dim dims[]{2, 5};
    const TensorType owned{DType::i32, dims};
    dims[0] = 17;
    CHECK(owned.shape().size() == 2);
    CHECK(owned == TensorType{DType::i32, {2, 5}});
    CHECK(owned != TensorType{DType::f32, {2, 5}});
    THROWS(std::invalid_argument, TensorType(static_cast<DType>(255)));
    return 0;
}
