#include "check.hpp"

int main() {
    using ir::DType;
    using ir::TensorType;
    ir::Graph g;
    const auto x = g.input({DType::f16, {2, 1, 4}});
    const auto y = g.input({DType::f16, {3, 1}});
    const auto scalar = g.input({DType::f16});
    const auto empty = g.input({DType::f16, {0, 4}});
    const auto xy = g.mul(x, y);
    CHECK(g.at(xy).type == TensorType{DType::f16, {2, 3, 4}});
    const auto yx = g.add(y, x);
    CHECK(g.at(yx).type == g.at(xy).type);
    CHECK(g.at(g.add(x, empty)).type == TensorType{DType::f16, {2, 0, 4}});
    CHECK(g.at(g.mul(scalar, scalar)).type == TensorType{DType::f16});
    const auto mixed = g.add(scalar, xy);
    CHECK(g.at(mixed).type == g.at(xy).type);
    const auto cast = g.cast(xy, DType::i64);
    CHECK(g.at(cast).type == TensorType{DType::i64, {2, 3, 4}});
    const auto matrix = g.reshape(cast, {6, 4});
    CHECK(g.at(matrix).type == TensorType{DType::i64, {6, 4}});
    const auto flat = g.reshape(empty, {0});
    CHECK(g.at(flat).type.elements() == 0);
    const auto count = g.view().nodes.size();
    THROWS(std::invalid_argument, g.mul(x, cast));
    THROWS(std::invalid_argument, g.add(y, empty));
    THROWS(std::invalid_argument, g.matmul(x, x));
    THROWS(std::invalid_argument, g.matmul(matrix, matrix));
    THROWS(std::invalid_argument, g.reshape(cast, {23}));
    THROWS(std::invalid_argument, g.cast(x, static_cast<DType>(99)));
    CHECK(g.view().nodes.size() == count);
    ir::verify(g.view());
    return 0;
}
